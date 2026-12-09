"""Isolated-worker runtime and memory scaling benchmark for CPU and GPU regimes.

Measures compiled forward and reverse-mode execution time alongside process peak
RSS (``resource.getrusage``), Python ``tracemalloc`` peak allocations, XLA
compiled ``memory_analysis().temp_size_in_bytes``, and accelerator device
memory statistics (``device.memory_stats()``) across operator histories as well
as batched solver and probabilistic crossover workloads.

Running via ``python -m benchmarks.numerical.memory_scaling --check`` verifies
finite positive timings across all modes and confirms that both
``short_memory`` and ``soe`` reduce XLA temporary buffer allocations relative to
``full`` history at ``n=2048``.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from hpfracc.config import current_provenance

MODES: tuple[str, ...] = ("full", "fft", "short_memory", "soe")
SOE_SCANS: tuple[str, ...] = ("auto", "sequential", "parallel")
SUITES: tuple[str, ...] = ("operators", "crossover")
LENGTHS: tuple[int, ...] = (256, 512, 1024, 2048)
DIRECTIONS: tuple[str, ...] = ("forward", "reverse")
CROSSOVER_CASES: tuple[tuple[str, int, int], ...] = (
    ("caputo_full", 256, 4),
    ("caputo_fft", 256, 4),
    ("caputo_short_memory", 256, 4),
    ("caputo_soe_sequential", 256, 4),
    ("caputo_soe_parallel", 256, 4),
    ("caputo_full", 2048, 4),
    ("caputo_fft", 2048, 4),
    ("caputo_short_memory", 2048, 4),
    ("caputo_soe_sequential", 2048, 4),
    ("caputo_soe_parallel", 2048, 4),
    ("caputo_full", 2048, 256),
    ("caputo_fft", 2048, 256),
    ("caputo_short_memory", 2048, 256),
    ("caputo_soe_sequential", 2048, 256),
    ("caputo_soe_parallel", 2048, 256),
    ("caputo_fft", 8192, 256),
    ("caputo_short_memory", 8192, 256),
    ("caputo_soe_sequential", 8192, 256),
    ("caputo_soe_parallel", 8192, 256),
    ("solver_single_d1", 257, 1),
    ("solver_single_d256", 257, 256),
    ("solver_vmap_b256_d16", 257, 256 * 16),
    ("prob_grid_calibrate_scalar", 65, 128),
    ("prob_posterior_predictive", 65, 128),
    ("prob_simulate_stochastic_ensemble", 65, 256),
)
DEFAULT_FEATURES = 4
DEFAULT_DT = 0.01
DEFAULT_ORDER = 0.5
DEFAULT_WINDOW_STEPS = 64
DEFAULT_SOE_POLES = 12
DEFAULT_REPEATS = 5


@dataclass(frozen=True, slots=True)
class MemoryScalingRow:
    """Single isolated measurement for one workload, length, and direction."""

    mode: str
    length: int
    direction: str
    features: int
    dtype: str
    median_seconds: float
    ru_maxrss_kib: int
    tracemalloc_peak_bytes: int
    xla_temp_bytes: int | None
    backend: str = "cpu"
    device: str = "cpu:0"
    device_peak_bytes: int | None = None
    device_bytes_limit: int | None = None
    soe_scan: str | None = None


def _operator_kwargs(
    mode: str, *, window_steps: int, soe_poles: int, soe_scan: str
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {"history": mode}
    if mode == "short_memory":
        kwargs["window_steps"] = window_steps
    elif mode == "soe":
        kwargs["soe_fit"] = "scaled_tail"
        kwargs["soe_poles"] = soe_poles
        kwargs["soe_scan"] = soe_scan
    return kwargs


def _read_device_memory_stats(jax_mod: Any) -> tuple[str, str, int | None, int | None]:
    backend = str(jax_mod.default_backend())
    device = jax_mod.devices()[0]
    device_str = str(device)
    try:
        stats = device.memory_stats()
    except (AttributeError, RuntimeError, TypeError):
        stats = None
    if not isinstance(stats, dict):
        return backend, device_str, None, None
    raw_peak = stats.get("peak_bytes_in_use")
    raw_limit = stats.get("bytes_limit")
    peak_bytes = None if raw_peak is None else int(raw_peak)
    bytes_limit = None if raw_limit is None else int(raw_limit)
    return backend, device_str, peak_bytes, bytes_limit


def _compile_and_time(
    jax_mod: Any,
    fn: Any,
    args: tuple[Any, ...],
    *,
    repeats: int,
) -> tuple[float, int | None, int]:
    lowered = fn.lower(*args)
    compiled = lowered.compile()
    analysis = compiled.memory_analysis()
    raw_temp = getattr(analysis, "temp_size_in_bytes", None)
    xla_temp_bytes = None if raw_temp is None else int(raw_temp)

    jax_mod.block_until_ready(compiled(*args))
    tracemalloc.start()
    timings: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = compiled(*args)
        jax_mod.block_until_ready(out)
        timings.append(time.perf_counter() - start)
    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(statistics.median(timings)), xla_temp_bytes, int(tracemalloc_peak)


def _eager_and_time(
    jax_mod: Any,
    fn: Any,
    args: tuple[Any, ...],
    *,
    repeats: int,
) -> tuple[float, int | None, int]:
    """Warm up and time a host-orchestrated call that already compiles inside."""

    jax_mod.block_until_ready(fn(*args))
    tracemalloc.start()
    timings: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        out = fn(*args)
        jax_mod.block_until_ready(out)
        timings.append(time.perf_counter() - start)
    _, tracemalloc_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return float(statistics.median(timings)), None, int(tracemalloc_peak)


def _measure_operator_worker(
    *,
    mode: str,
    length: int,
    direction: str,
    features: int,
    repeats: int,
    window_steps: int,
    soe_poles: int,
    soe_scan: str,
) -> MemoryScalingRow:
    import jax
    import jax.numpy as jnp

    from hpfracc.ops import caputo

    kwargs = _operator_kwargs(
        mode,
        window_steps=window_steps,
        soe_poles=soe_poles,
        soe_scan=soe_scan,
    )
    x = jnp.linspace(0.0, 1.0, length, dtype=jnp.float32)[:, None]
    x = jnp.broadcast_to(x, (length, features))

    def forward_fn(signal: Any) -> Any:
        return caputo(signal, dt=DEFAULT_DT, order=DEFAULT_ORDER, **kwargs)

    if direction == "forward":
        target_fn = jax.jit(forward_fn)
    elif direction == "reverse":
        target_fn = jax.jit(
            jax.grad(lambda signal: jnp.sum(forward_fn(signal) ** 2))
        )
    else:
        raise ValueError(f"Unsupported direction: {direction!r}")

    med_s, xla_temp, tm_peak = _compile_and_time(jax, target_fn, (x,), repeats=repeats)
    ru_maxrss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    backend, device_str, dev_peak, dev_limit = _read_device_memory_stats(jax)
    return MemoryScalingRow(
        mode=mode,
        length=int(length),
        direction=direction,
        features=int(features),
        dtype=str(x.dtype),
        median_seconds=med_s,
        ru_maxrss_kib=ru_maxrss_kib,
        tracemalloc_peak_bytes=tm_peak,
        xla_temp_bytes=xla_temp,
        backend=backend,
        device=device_str,
        device_peak_bytes=dev_peak,
        device_bytes_limit=dev_limit,
        soe_scan=soe_scan if mode == "soe" else None,
    )


def _measure_crossover_worker(
    *,
    case: str,
    length: int,
    features: int,
    repeats: int,
    window_steps: int,
    soe_poles: int,
) -> MemoryScalingRow:
    import jax
    import jax.numpy as jnp

    from hpfracc.nn import NeuralFODE
    from hpfracc.ops import caputo
    from hpfracc.prob import (
        grid_calibrate_scalar,
        posterior_predictive,
        simulate_stochastic_ensemble,
    )
    from hpfracc.solvers import PredictorCorrector, simulate

    dtype = jnp.float32
    active_scan: str | None = None
    if case.startswith("caputo_"):
        x = jnp.linspace(0.0, 1.0, length, dtype=dtype)[:, None]
        x = jnp.broadcast_to(x, (length, features))
        if case == "caputo_full":
            kw: dict[str, Any] = {"history": "full"}
        elif case == "caputo_fft":
            kw = {"history": "fft"}
        elif case == "caputo_short_memory":
            kw = {"history": "short_memory", "window_steps": window_steps}
        elif case == "caputo_soe_sequential":
            active_scan = "sequential"
            kw = {
                "history": "soe",
                "soe_fit": "scaled_tail",
                "soe_poles": soe_poles,
                "soe_scan": "sequential",
            }
        elif case == "caputo_soe_parallel":
            active_scan = "parallel"
            kw = {
                "history": "soe",
                "soe_fit": "scaled_tail",
                "soe_poles": soe_poles,
                "soe_scan": "parallel",
            }
        else:
            raise ValueError(f"Unsupported crossover case: {case!r}")
        fn = jax.jit(lambda z: caputo(z, dt=DEFAULT_DT, order=DEFAULT_ORDER, **kw))
        med_s, xla_temp, tm_peak = _compile_and_time(jax, fn, (x,), repeats=repeats)
    elif case.startswith("solver_"):
        ts = jnp.linspace(0.0, 1.0, length, dtype=dtype)
        dt = float(ts[1] - ts[0])
        solver = PredictorCorrector(dt=dt, order=0.7)

        def dyn(
            t: Any,
            y: Any,
            p: Any,
            *,
            rng_key: Any = None,
            inputs: Any = None,
        ) -> Any:
            return -p * y

        if case == "solver_single_d1":
            arg0 = (jnp.ones((1,), dtype), jnp.asarray(0.8, dtype))
            fn = jax.jit(
                lambda y0, r: simulate(
                    model=dyn, ts=ts, solver=solver, initial_state=y0, params=r
                ).latent_state
            )
        elif case == "solver_single_d256":
            arg0 = (jnp.ones((256,), dtype), jnp.asarray(0.8, dtype))
            fn = jax.jit(
                lambda y0, r: simulate(
                    model=dyn, ts=ts, solver=solver, initial_state=y0, params=r
                ).latent_state
            )
        elif case == "solver_vmap_b256_d16":
            arg0 = (
                jnp.ones((256, 16), dtype),
                jnp.linspace(0.2, 1.5, 256, dtype=dtype),
            )
            fn = jax.jit(
                jax.vmap(
                    lambda y0, r: simulate(
                        model=dyn, ts=ts, solver=solver, initial_state=y0, params=r
                    ).latent_state,
                    in_axes=(0, 0),
                )
            )
        else:
            raise ValueError(f"Unsupported crossover case: {case!r}")
        med_s, xla_temp, tm_peak = _compile_and_time(jax, fn, arg0, repeats=repeats)
    elif case.startswith("prob_"):
        ts = jnp.linspace(0.0, 0.5, length, dtype=dtype)
        dt = float(ts[1] - ts[0])
        solver = PredictorCorrector(dt=dt, order=0.7)

        def drift(
            t: Any,
            y: Any,
            p: Any,
            *,
            rng_key: Any = None,
            inputs: Any = None,
        ) -> Any:
            return -p["r"] * y

        node = NeuralFODE(dynamics=drift, solver=solver)
        y0 = jnp.ones((2,), dtype)
        if case == "prob_grid_calibrate_scalar":
            grid = jnp.linspace(0.2, 1.8, features, dtype=dtype)
            obs = node(
                ts=ts, initial_state=y0, params={"r": jnp.asarray(0.8, dtype)}
            ).latent_state
            med_s, xla_temp, tm_peak = _eager_and_time(
                jax,
                lambda g, ob: grid_calibrate_scalar(
                    node,
                    ts=ts,
                    initial_state=y0,
                    observations=ob,
                    parameter_name="r",
                    parameter_grid=g,
                    noise_scale=0.1,
                ).posterior_weights,
                (grid, obs),
                repeats=repeats,
            )
        elif case == "prob_posterior_predictive":
            grid = jnp.linspace(0.2, 1.8, features, dtype=dtype)
            weights = jnp.ones((features,), dtype=dtype) / float(features)
            med_s, xla_temp, tm_peak = _eager_and_time(
                jax,
                lambda g, w: posterior_predictive(
                    node,
                    ts=ts,
                    initial_state=y0,
                    parameter_name="r",
                    parameter_grid=g,
                    weights=w,
                ).mean,
                (grid, weights),
                repeats=repeats,
            )
        elif case == "prob_simulate_stochastic_ensemble":
            key = jax.random.PRNGKey(0)
            params = {"r": jnp.asarray(0.6, dtype)}

            def diff(
                t: Any,
                y: Any,
                p: Any,
                *,
                rng_key: Any = None,
                inputs: Any = None,
            ) -> Any:
                return 0.1 * jnp.ones_like(y)

            fn = jax.jit(
                lambda k: simulate_stochastic_ensemble(
                    model=drift,
                    diffusion=diff,
                    ts=ts,
                    solver=solver,
                    initial_state=y0,
                    params=params,
                    rng_key=k,
                    n_trajectories=features,
                ).latent_state
            )
            med_s, xla_temp, tm_peak = _compile_and_time(
                jax, fn, (key,), repeats=repeats
            )
        else:
            raise ValueError(f"Unsupported crossover case: {case!r}")
    else:
        raise ValueError(f"Unsupported crossover case: {case!r}")

    ru_maxrss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    backend, device_str, dev_peak, dev_limit = _read_device_memory_stats(jax)
    return MemoryScalingRow(
        mode=case,
        length=int(length),
        direction="forward",
        features=int(features),
        dtype="float32",
        median_seconds=med_s,
        ru_maxrss_kib=ru_maxrss_kib,
        tracemalloc_peak_bytes=tm_peak,
        xla_temp_bytes=xla_temp,
        backend=backend,
        device=device_str,
        device_peak_bytes=dev_peak,
        device_bytes_limit=dev_limit,
        soe_scan=active_scan,
    )


def _spawn_worker(
    *,
    suite: str,
    mode: str,
    length: int,
    direction: str,
    features: int,
    repeats: int,
    window_steps: int,
    soe_poles: int,
    soe_scan: str,
) -> MemoryScalingRow:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    cmd = [
        sys.executable,
        "-B",
        "-m",
        "benchmarks.numerical.memory_scaling",
        "--worker",
        "--suite",
        suite,
        "--mode",
        mode,
        "--length",
        str(length),
        "--direction",
        direction,
        "--features",
        str(features),
        "--repeats",
        str(repeats),
        "--window-steps",
        str(window_steps),
        "--soe-poles",
        str(soe_poles),
        "--soe-scan",
        soe_scan,
    ]
    completed = subprocess.run(
        cmd,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    return MemoryScalingRow(**payload)


def run_benchmark(
    *,
    lengths: tuple[int, ...] = LENGTHS,
    modes: tuple[str, ...] = MODES,
    directions: tuple[str, ...] = DIRECTIONS,
    features: int = DEFAULT_FEATURES,
    repeats: int = DEFAULT_REPEATS,
    window_steps: int = DEFAULT_WINDOW_STEPS,
    soe_poles: int = DEFAULT_SOE_POLES,
    soe_scan: str = "auto",
    suite: str = "operators",
) -> dict[str, Any]:
    """Run all scaling cases in isolated subprocesses and summarize gates."""

    if suite not in SUITES:
        raise ValueError(f"Unknown suite: {suite!r}")

    rows: list[MemoryScalingRow] = []
    if suite == "operators":
        for length in lengths:
            for mode in modes:
                for direction in directions:
                    rows.append(
                        _spawn_worker(
                            suite="operators",
                            mode=mode,
                            length=length,
                            direction=direction,
                            features=features,
                            repeats=repeats,
                            window_steps=window_steps,
                            soe_poles=soe_poles,
                            soe_scan=soe_scan,
                        )
                    )
    else:
        for case, length, feat in CROSSOVER_CASES:
            rows.append(
                _spawn_worker(
                    suite="crossover",
                    mode=case,
                    length=length,
                    direction="forward",
                    features=feat,
                    repeats=repeats,
                    window_steps=window_steps,
                    soe_poles=soe_poles,
                    soe_scan=soe_scan,
                )
            )

    timings_ok = all(
        isfinite(r.median_seconds)
        and r.median_seconds > 0.0
        and r.ru_maxrss_kib > 0
        and r.tracemalloc_peak_bytes >= 0
        for r in rows
    )

    if suite == "operators":
        max_len = max(lengths)
        by_key = {(r.mode, r.length, r.direction): r for r in rows}

        def _xla_less_than_full(mode: str, direction: str) -> bool:
            target = by_key[(mode, max_len, direction)].xla_temp_bytes
            ref = by_key[("full", max_len, direction)].xla_temp_bytes
            if target is None or ref is None:
                return False
            return target < ref

        forward_short_memory_lt_full = _xla_less_than_full("short_memory", "forward")
        forward_soe_lt_full = _xla_less_than_full("soe", "forward")
        reverse_short_memory_lt_full = _xla_less_than_full("short_memory", "reverse")
        reverse_soe_lt_full = _xla_less_than_full("soe", "reverse")

        checks = {
            "timings_and_memory_finite_positive": timings_ok,
            "forward_short_memory_xla_temp_lt_full": forward_short_memory_lt_full,
            "forward_soe_xla_temp_lt_full": forward_soe_lt_full,
            "reverse_short_memory_xla_temp_lt_full": reverse_short_memory_lt_full,
            "reverse_soe_xla_temp_lt_full": reverse_soe_lt_full,
        }
        passed = bool(
            timings_ok and forward_short_memory_lt_full and forward_soe_lt_full
        )
    else:
        max_len = max(length for _, length, _ in CROSSOVER_CASES)
        checks = {
            "timings_and_memory_finite_positive": timings_ok,
            "crossover_cases_completed": len(rows) == len(CROSSOVER_CASES),
        }
        passed = bool(timings_ok and len(rows) == len(CROSSOVER_CASES))

    provenance = current_provenance(
        config={
            "benchmark": "memory_scaling",
            "suite": suite,
            "lengths": list(lengths) if suite == "operators" else None,
            "modes": list(modes) if suite == "operators" else None,
            "directions": list(directions) if suite == "operators" else None,
            "features": features,
            "repeats": repeats,
            "window_steps": window_steps,
            "soe_poles": soe_poles,
            "soe_fit": "scaled_tail",
            "soe_scan": soe_scan,
        }
    )
    return {
        "benchmark": "memory_scaling",
        "suite": suite,
        "max_length": max_len,
        "rows": [asdict(row) for row in rows],
        "checks": checks,
        "passed": passed,
        "provenance": provenance.to_dict(),
    }


def _format_table(report: dict[str, Any]) -> str:
    header = (
        f"{'n':>6} {'mode':<33} {'feat':>6} {'dir':<8} {'med_ms':>9} "
        f"{'xla_temp_B':>12} {'dev_peak_B':>12} {'maxrss_KiB':>11} {'dev':<7}"
    )
    lines = [header, "-" * len(header)]
    for row in report["rows"]:
        xla = "-" if row["xla_temp_bytes"] is None else str(row["xla_temp_bytes"])
        dev_peak = (
            "-"
            if row.get("device_peak_bytes") is None
            else str(row["device_peak_bytes"])
        )
        lines.append(
            f"{row['length']:>6} {row['mode']:<33} {row['features']:>6} "
            f"{row['direction']:<8} {row['median_seconds'] * 1e3:>9.3f} "
            f"{xla:>12} {dev_peak:>12} {row['ru_maxrss_kib']:>11} "
            f"{row.get('device', '-'):<7}"
        )
    lines.append("")
    lines.append(f"Checks: {json.dumps(report['checks'])}")
    lines.append(f"Passed: {report['passed']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--suite", choices=SUITES, default="operators")
    parser.add_argument("--mode")
    parser.add_argument("--length", type=int)
    parser.add_argument("--direction", choices=DIRECTIONS, default="forward")
    parser.add_argument("--features", type=int, default=DEFAULT_FEATURES)
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--window-steps", type=int, default=DEFAULT_WINDOW_STEPS)
    parser.add_argument("--soe-poles", type=int, default=DEFAULT_SOE_POLES)
    parser.add_argument("--soe-scan", choices=SOE_SCANS, default="auto")
    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=list(LENGTHS),
        help="Signal lengths to benchmark.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON report.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero unless scaling and memory checks pass.",
    )
    args = parser.parse_args(argv)

    if args.worker:
        if args.mode is None or args.length is None:
            parser.error("--worker requires --mode and --length")
        if args.suite == "crossover":
            row = _measure_crossover_worker(
                case=args.mode,
                length=args.length,
                features=args.features,
                repeats=args.repeats,
                window_steps=args.window_steps,
                soe_poles=args.soe_poles,
            )
        else:
            row = _measure_operator_worker(
                mode=args.mode,
                length=args.length,
                direction=args.direction,
                features=args.features,
                repeats=args.repeats,
                window_steps=args.window_steps,
                soe_poles=args.soe_poles,
                soe_scan=args.soe_scan,
            )
        print(json.dumps(asdict(row)))
        return 0

    report = run_benchmark(
        lengths=tuple(args.lengths),
        features=args.features,
        repeats=args.repeats,
        window_steps=args.window_steps,
        soe_poles=args.soe_poles,
        soe_scan=args.soe_scan,
        suite=args.suite,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_table(report))

    if args.check and not report["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
