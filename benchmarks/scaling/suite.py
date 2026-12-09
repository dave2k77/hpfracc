"""Sequence-length, node-count, and vmap-batching scaling benchmarks."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import statistics
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import current_provenance


@dataclass(frozen=True, slots=True)
class ScalingBenchmarkRow:
    """One benchmark row matching the repository CSV report convention."""

    area: str
    case: str
    metric: str
    value: float
    passed: bool
    details: str


def _read_device_stats(jax_mod: Any) -> tuple[str, str, int | None]:
    backend = str(jax_mod.default_backend())
    device = jax_mod.devices()[0]
    device_str = str(device)
    try:
        stats = device.memory_stats()
    except (AttributeError, RuntimeError, TypeError):
        stats = None
    if not isinstance(stats, dict) or stats.get("peak_bytes_in_use") is None:
        return backend, device_str, None
    return backend, device_str, int(stats["peak_bytes_in_use"])


def _all_finite(jax_mod: Any, jnp_mod: Any, tree: Any) -> bool:
    leaves = jax_mod.tree_util.tree_leaves(tree)
    return all(bool(jnp_mod.all(jnp_mod.isfinite(leaf))) for leaf in leaves)


def _measure_jit(
    jax_mod: Any,
    jnp_mod: Any,
    fn: Callable[..., Any],
    *args: Any,
    repeats: int = 5,
) -> dict[str, Any]:
    """Measure cold compile+first-run time, steady median time, and memory."""

    t0 = time.perf_counter()
    first_out = fn(*args)
    jax_mod.block_until_ready(first_out)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    finite_ok = _all_finite(jax_mod, jnp_mod, first_out)

    timings_ms: list[float] = []
    tracemalloc.start()
    try:
        for _ in range(repeats):
            start = time.perf_counter()
            out = fn(*args)
            jax_mod.block_until_ready(out)
            timings_ms.append((time.perf_counter() - start) * 1000.0)
        _, tm_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    steady_ms = float(statistics.median(timings_ms))
    ru_maxrss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    backend, device_str, dev_peak = _read_device_stats(jax_mod)
    return {
        "compile_ms": compile_ms,
        "steady_ms": steady_ms,
        "finite_ok": finite_ok,
        "ru_maxrss_kib": ru_maxrss_kib,
        "tracemalloc_peak_bytes": int(tm_peak),
        "device_peak_bytes": dev_peak,
        "backend": backend,
        "device": device_str,
    }


def generate_report(
    *,
    dtype: str = "float32",
    repeats: int = 5,
    quick: bool = False,
) -> dict[str, Any]:
    """Execute sequence, node-count, and batching benchmarks."""

    if dtype not in ("float32", "float64"):
        raise ValueError(f"Expected dtype in ('float32', 'float64'), got {dtype!r}.")
    if repeats < 1:
        raise ValueError(f"Expected positive repeats, got {repeats!r}.")

    import jax
    import jax.numpy as jnp

    import hpfracc as hp

    work_dtype = jnp.float64 if dtype == "float64" else jnp.float32
    rows: list[ScalingBenchmarkRow] = []
    records: list[dict[str, Any]] = []

    # 1. Sequence-length scaling for FFT and SOE operators
    seq_lengths = (128, 512) if quick else (128, 512, 2048)
    n_features = 16
    for mode in ("fft", "soe"):
        mode_times: list[float] = []
        mode_finite = True
        for n_time in seq_lengths:
            x = jnp.linspace(0.0, 1.0, n_time, dtype=work_dtype)[:, None]
            x = jnp.broadcast_to(x, (n_time, n_features))
            if mode == "fft":

                def op_fn(sig: Any) -> Any:
                    return hp.ops.caputo(sig, dt=0.01, order=0.5, history="fft")
            else:

                def op_fn(sig: Any) -> Any:
                    return hp.ops.caputo(
                        sig,
                        dt=0.01,
                        order=0.5,
                        history="soe",
                        soe_fit="scaled_tail",
                        soe_poles=12,
                        soe_scan="auto",
                    )

            jit_op = jax.jit(op_fn)
            stats = _measure_jit(jax, jnp, jit_op, x, repeats=repeats)
            mode_finite = mode_finite and stats["finite_ok"]
            mode_times.append(stats["steady_ms"])
            per_unit_ms = stats["steady_ms"] / n_time
            records.append(
                {
                    "group": "sequence_scaling",
                    "case": f"caputo_{mode}_n{n_time}",
                    "size_param": n_time,
                    "per_unit_ms": per_unit_ms,
                    "dtype": str(x.dtype),
                    **stats,
                }
            )

        ratio = mode_times[-1] / max(mode_times[0], 1e-9)
        passed = (
            mode_finite
            and all(isfinite(t) and t > 0.0 for t in mode_times)
            and isfinite(ratio)
        )
        last_rec = records[-1]
        rows.append(
            ScalingBenchmarkRow(
                area="scaling",
                case=f"sequence_caputo_{mode}",
                metric="steady_ms_max_n",
                value=mode_times[-1],
                passed=passed,
                details=(
                    f"lengths={list(seq_lengths)}; "
                    f"steady_ms={[round(t, 4) for t in mode_times]}; "
                    f"compile_ms_last={last_rec['compile_ms']:.2f}; "
                    f"ratio={ratio:.2f}x; backend={last_rec['backend']}; "
                    f"dev_peak_B={last_rec['device_peak_bytes']}"
                ),
            )
        )

    # 2. Node-count scaling on synthetic PhantomBrain forward model
    node_counts = (8, 16) if quick else (8, 16, 32)
    ts_brain = jnp.linspace(0.0, 3.2, 65, dtype=work_dtype)
    dt_brain = float(ts_brain[1] - ts_brain[0])
    solver_brain = hp.solvers.PredictorCorrector(
        dt=dt_brain, order=jnp.asarray(0.8, dtype=work_dtype)
    )
    node_times: list[float] = []
    node_finite = True
    for idx, n_nodes in enumerate(node_counts):
        k_conn, k_lead = jax.random.split(jax.random.PRNGKey(100 + idx), 2)
        conn = hp.brain.random_modular(
            n_nodes,
            n_modules=2,
            rng_key=k_conn,
            target_spectral_radius=1.0,
            dtype=work_dtype,
        )
        node_model = hp.brain.FractionalWilsonCowan(connectivity=conn)
        lead_field = hp.observe.LinearLeadField.synthetic(
            8, n_nodes, rng_key=k_lead, zero_mean_reference=True, dtype=work_dtype
        )
        phantom = hp.brain.PhantomBrain(
            connectome=conn, node_model=node_model, observation=lead_field
        )
        y0 = phantom.initial_state(e0=0.12, i0=0.10, dtype=work_dtype)
        params_wc = {
            "g": jnp.asarray(0.45, dtype=work_dtype),
            "p_ext": jnp.asarray(0.3, dtype=work_dtype),
        }

        def sim_brain(
            init_state: Any, _phantom: Any = phantom, _params: Any = params_wc
        ) -> Any:
            out = _phantom.simulate(
                ts=ts_brain,
                solver=solver_brain,
                initial_state=init_state,
                params=_params,
                stochastic=False,
                observe=True,
                observation_mode="deterministic",
            )
            assert out.observation is not None
            return out.simulation.latent_state, out.observation.signals

        jit_brain = jax.jit(sim_brain)
        stats = _measure_jit(jax, jnp, jit_brain, y0, repeats=repeats)
        node_finite = node_finite and stats["finite_ok"]
        node_times.append(stats["steady_ms"])
        records.append(
            {
                "group": "node_scaling",
                "case": f"phantom_nodes_{n_nodes}",
                "size_param": n_nodes,
                "per_unit_ms": stats["steady_ms"] / n_nodes,
                "dtype": str(y0.dtype),
                **stats,
            }
        )

    last_node = records[-1]
    node_passed = node_finite and all(isfinite(t) and t > 0.0 for t in node_times)
    rows.append(
        ScalingBenchmarkRow(
            area="scaling",
            case="node_phantom_brain",
            metric="steady_ms_max_nodes",
            value=node_times[-1],
            passed=node_passed,
            details=(
                f"n_nodes={list(node_counts)}; "
                f"steady_ms={[round(t, 4) for t in node_times]}; "
                f"compile_ms_last={last_node['compile_ms']:.2f}; "
                f"backend={last_node['backend']}; "
                f"dev_peak_B={last_node['device_peak_bytes']}"
            ),
        )
    )

    # 3. Batching efficiency via jax.vmap over Caputo solver trajectories
    batch_sizes = (1, 16) if quick else (1, 16, 64)
    ts_batch = jnp.linspace(0.0, 2.0, 65, dtype=work_dtype)
    dt_batch = float(ts_batch[1] - ts_batch[0])
    solver_batch = hp.solvers.PredictorCorrector(
        dt=dt_batch, order=jnp.asarray(0.75, dtype=work_dtype)
    )
    state_dim = 8

    def batch_dynamics(
        t: Any,
        state: Any,
        params: Any,
        *,
        rng_key: Any = None,
        inputs: Any = None,
    ) -> Any:
        del t, rng_key, inputs
        return params["rate"] * state - jnp.asarray(0.05, dtype=work_dtype) * (state**3)

    per_traj_ms: list[float] = []
    batch_finite = True
    for batch_size in batch_sizes:
        y0_batch = jnp.ones((batch_size, state_dim), dtype=work_dtype)
        rates = jnp.linspace(-1.2, -0.4, batch_size, dtype=work_dtype)

        def run_one(init_s: Any, rate_s: Any) -> Any:
            return hp.solvers.simulate(
                model=batch_dynamics,
                ts=ts_batch,
                solver=solver_batch,
                initial_state=init_s,
                params={"rate": rate_s},
            ).latent_state

        jit_batched = jax.jit(jax.vmap(run_one))
        stats = _measure_jit(jax, jnp, jit_batched, y0_batch, rates, repeats=repeats)
        batch_finite = batch_finite and stats["finite_ok"]
        per_unit = stats["steady_ms"] / batch_size
        per_traj_ms.append(per_unit)
        records.append(
            {
                "group": "batching_efficiency",
                "case": f"solver_vmap_b{batch_size}",
                "size_param": batch_size,
                "per_unit_ms": per_unit,
                "dtype": str(y0_batch.dtype),
                **stats,
            }
        )

    batch_speedup = per_traj_ms[0] / max(per_traj_ms[-1], 1e-12)
    last_batch = records[-1]
    batch_passed = batch_finite and isfinite(batch_speedup) and batch_speedup > 1.0
    rows.append(
        ScalingBenchmarkRow(
            area="scaling",
            case="batching_vmap_solver",
            metric="per_trajectory_speedup",
            value=batch_speedup,
            passed=batch_passed,
            details=(
                f"batch_sizes={list(batch_sizes)}; "
                f"per_traj_ms={[round(t, 4) for t in per_traj_ms]}; "
                f"speedup={batch_speedup:.2f}x; "
                f"backend={last_batch['backend']}; "
                f"dev_peak_B={last_batch['device_peak_bytes']}"
            ),
        )
    )

    provenance = current_provenance(
        config={
            "benchmark": "benchmarks.scaling.suite",
            "dtype": dtype,
            "repeats": int(repeats),
            "quick": bool(quick),
        }
    )
    return {
        "provenance": provenance.to_dict(),
        "disclaimer": NON_CLINICAL_DISCLAIMER,
        "rows": rows,
        "records": records,
    }


def generate_rows(
    *,
    dtype: str = "float32",
    repeats: int = 5,
    quick: bool = False,
) -> list[ScalingBenchmarkRow]:
    """Execute scaling benchmarks and return CSV summary rows."""

    return list(generate_report(dtype=dtype, repeats=repeats, quick=quick)["rows"])


def write_csv(rows: Iterable[ScalingBenchmarkRow], stream: object = sys.stdout) -> None:
    """Write benchmark rows as CSV."""

    writer = csv.DictWriter(
        stream,
        fieldnames=["area", "case", "metric", "value", "passed", "details"],
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(asdict(row))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if any scaling benchmark row fails.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print JSON output with compile/steady timing and memory records.",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Target floating-point precision.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="Number of warmed invocations for steady-state median timing.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced grid/node/batch counts for fast checks.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = generate_report(dtype=args.dtype, repeats=args.repeats, quick=args.quick)
    rows: list[ScalingBenchmarkRow] = report["rows"]
    if args.json:
        payload = {
            "provenance": report["provenance"],
            "disclaimer": report["disclaimer"],
            "rows": [asdict(row) for row in rows],
            "records": report["records"],
        }
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        write_csv(rows, sys.stdout)
    return int(args.check and (not rows or not all(row.passed for row in rows)))


if __name__ == "__main__":
    raise SystemExit(main())
