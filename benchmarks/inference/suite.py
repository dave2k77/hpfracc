"""Inference benchmarks for VI, HMC, posterior predictive checks, and SBC."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import current_provenance


@dataclass(frozen=True, slots=True)
class InferenceBenchmarkRow:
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


def generate_report(
    *,
    seed: int = 0,
    dtype: str = "float32",
    quick: bool = False,
) -> dict[str, Any]:
    """Run inference benchmarks and return structured rows, details, and provenance."""

    if dtype not in ("float32", "float64"):
        raise ValueError(f"Expected dtype in ('float32', 'float64'), got {dtype!r}.")

    import jax
    import jax.numpy as jnp

    import hpfracc as hp

    work_dtype = jnp.float64 if dtype == "float64" else jnp.float32
    order = jnp.asarray(0.75, dtype=work_dtype)
    ts = jnp.linspace(0.0, 1.0, 21, dtype=work_dtype)
    dt = float(ts[1] - ts[0])
    solver = hp.solvers.PredictorCorrector(dt=dt, order=order)

    def linear_dynamics(
        t: Any,
        state: Any,
        params: Any,
        *,
        rng_key: Any = None,
        inputs: Any = None,
    ) -> Any:
        del t, rng_key, inputs
        return params["rate"] * state

    model = hp.nn.NeuralFODE(dynamics=linear_dynamics, solver=solver)
    y0 = jnp.array([1.0], dtype=work_dtype)
    true_rate = -0.8
    noise_scale = 0.03

    clean = model(
        ts=ts,
        initial_state=y0,
        params={"rate": jnp.asarray(true_rate, dtype=work_dtype)},
    ).latent_state
    key_obs, key_vi, key_hmc, key_ppc, key_sbc = jax.random.split(
        jax.random.PRNGKey(seed), 5
    )
    obs = clean + jnp.asarray(noise_scale, dtype=work_dtype) * jax.random.normal(
        key_obs, clean.shape, dtype=work_dtype
    )

    def log_post(params: Any) -> Any:
        prior = -0.5 * (params["rate"] / 2.0) ** 2
        pred = model(ts=ts, initial_state=y0, params=params).latent_state
        return prior + hp.prob.gaussian_log_likelihood(
            pred, obs, noise_scale=noise_scale
        )

    rows: list[InferenceBenchmarkRow] = []
    details: list[dict[str, Any]] = []

    # 1. Variational inference benchmark
    init_params = {"rate": jnp.asarray(-0.5, dtype=work_dtype)}
    vi_steps = 120 if quick else 250
    vi_t0 = time.perf_counter()
    vi_res = hp.prob.fit_vi(
        log_post,
        init_params,
        rng_key=key_vi,
        n_steps=vi_steps,
        n_mc_samples=8 if quick else 16,
        n_posterior_samples=64 if quick else 256,
        init_log_scale=-2.5,
    )
    jax.block_until_ready(vi_res.samples)
    vi_wall = time.perf_counter() - vi_t0
    vi_mean = float(vi_res.loc["rate"])
    vi_std = float(vi_res.scale["rate"])
    vi_err = abs(vi_mean - true_rate)
    vi_passed = (
        isfinite(vi_mean)
        and isfinite(vi_std)
        and vi_std > 0.0
        and vi_err < 0.15
        and str(vi_res.loc["rate"].dtype) == dtype
    )
    backend, device_str, dev_peak = _read_device_stats(jax)
    ru_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rows.append(
        InferenceBenchmarkRow(
            area="inference",
            case="vi_linear_fode",
            metric="abs_error",
            value=vi_err,
            passed=vi_passed,
            details=(
                f"wall_s={vi_wall:.4f}; vi_mean={vi_mean:.4f}; vi_std={vi_std:.4f}; "
                f"steps={vi_steps}; dtype={vi_res.loc['rate'].dtype}; "
                f"backend={backend}; dev_peak_B={dev_peak}"
            ),
        )
    )
    details.append(
        {
            "case": "vi_linear_fode",
            "wall_seconds": vi_wall,
            "vi_mean": vi_mean,
            "vi_std": vi_std,
            "abs_error": vi_err,
            "steps": vi_steps,
            "dtype": str(vi_res.loc["rate"].dtype),
            "backend": backend,
            "device": device_str,
            "ru_maxrss_kib": ru_kib,
            "device_peak_bytes": dev_peak,
            "passed": vi_passed,
        }
    )

    # 2. Multi-chain HMC + PPC benchmark
    hmc_samples = 80 if quick else 200
    hmc_warmup = 50 if quick else 100
    hmc_t0 = time.perf_counter()
    hmc_res = hp.prob.sample_hmc(
        log_post,
        vi_res.loc,
        rng_key=key_hmc,
        n_samples=hmc_samples,
        n_warmup=hmc_warmup,
        n_chains=2,
        step_size=0.008,
        n_leapfrog=3,
    )
    flat_samples = hp.prob.flatten_chains(hmc_res.samples)
    predictive = hp.prob.posterior_predictive_samples(
        model,
        ts=ts,
        initial_state=y0,
        param_samples=flat_samples,
        interval_mass=0.9,
        observation_noise_scale=noise_scale,
        rng_key=key_ppc,
    )
    ppc = hp.prob.posterior_predictive_check(predictive, obs, nominal_coverage=0.9)
    jax.block_until_ready(predictive.trajectories)
    hmc_wall = time.perf_counter() - hmc_t0

    hmc_mean = float(jnp.mean(flat_samples["rate"]))
    hmc_err = abs(hmc_mean - true_rate)
    hmc_rhat = float(hmc_res.rhat["rate"])
    hmc_ess = float(hmc_res.ess["rate"])
    ess_per_sec = hmc_ess / max(hmc_wall, 1e-9)
    min_ess = 20.0 if quick else 40.0
    hmc_passed = (
        isfinite(hmc_mean)
        and isfinite(hmc_rhat)
        and isfinite(hmc_ess)
        and hmc_rhat < 1.1
        and hmc_ess >= min_ess
        and int(hmc_res.n_divergences) == 0
        and hmc_err < 0.15
        and 0.5 <= float(ppc.empirical_coverage) <= 1.0
        and str(hmc_res.samples["rate"].dtype) == dtype
    )
    backend, device_str, dev_peak = _read_device_stats(jax)
    ru_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rows.append(
        InferenceBenchmarkRow(
            area="inference",
            case="hmc_linear_fode",
            metric="ess_per_sec",
            value=ess_per_sec,
            passed=hmc_passed,
            details=(
                f"wall_s={hmc_wall:.4f}; mean={hmc_mean:.4f}; err={hmc_err:.4f}; "
                f"rhat={hmc_rhat:.4f}; ess={hmc_ess:.1f}; "
                f"divergences={hmc_res.n_divergences}; "
                f"ppc_cov={ppc.empirical_coverage:.3f}; "
                f"ppc_rmse={ppc.rmse:.4f}; backend={backend}"
            ),
        )
    )
    details.append(
        {
            "case": "hmc_linear_fode",
            "wall_seconds": hmc_wall,
            "hmc_mean": hmc_mean,
            "abs_error": hmc_err,
            "rhat": hmc_rhat,
            "ess": hmc_ess,
            "ess_per_sec": ess_per_sec,
            "n_divergences": int(hmc_res.n_divergences),
            "ppc_coverage": float(ppc.empirical_coverage),
            "ppc_rmse": float(ppc.rmse),
            "dtype": str(hmc_res.samples["rate"].dtype),
            "backend": backend,
            "device": device_str,
            "ru_maxrss_kib": ru_kib,
            "device_peak_bytes": dev_peak,
            "passed": hmc_passed,
        }
    )

    # 3. Conjugate Simulation-Based Calibration (SBC) benchmark
    sigma_y = 0.7
    n_reps = 16 if quick else 24
    n_bins = 4 if quick else 8

    def prior_sample(key: Any) -> dict[str, Any]:
        return {"theta": jax.random.normal(key, (), dtype=work_dtype)}

    def simulate_obs(theta: dict[str, Any], key: Any) -> Any:
        return theta["theta"] + jnp.asarray(
            sigma_y, dtype=work_dtype
        ) * jax.random.normal(key, (), dtype=work_dtype)

    def sbc_log_post(theta: dict[str, Any], y_obs: Any) -> Any:
        t = theta["theta"]
        return -0.5 * (t**2) - 0.5 * ((y_obs - t) / sigma_y) ** 2

    sbc_sampler = hp.prob.HMCSampler(
        sbc_log_post,
        step_size=0.3,
        n_leapfrog=5,
        target_accept=0.8,
        adapt_step_size=True,
        has_context=True,
    )

    def infer_calibrated(y_obs: Any, key: Any) -> Any:
        res = sbc_sampler.sample(
            {"theta": jnp.asarray(0.0, dtype=work_dtype)},
            rng_key=key,
            n_warmup=30 if quick else 50,
            n_samples=15,
            n_chains=1,
            thin=2,
            init_jitter=0.05,
            context=y_obs,
        )
        return hp.prob.flatten_chains(res.samples)

    sbc_t0 = time.perf_counter()
    sbc_res = hp.prob.simulation_based_calibration(
        prior_sample,
        simulate_obs,
        infer_calibrated,
        rng_key=key_sbc,
        n_replications=n_reps,
        n_bins=n_bins,
    )
    jax.block_until_ready(sbc_res.ranks)
    sbc_wall = time.perf_counter() - sbc_t0

    chi2_p = float(sbc_res.chi2_pvalue[0])
    ecdf_diff = float(sbc_res.max_ecdf_diff[0])
    rank_z = float(sbc_res.rank_mean_z[0])
    sbc_passed = (
        isfinite(chi2_p)
        and isfinite(ecdf_diff)
        and isfinite(rank_z)
        and chi2_p > 0.001
        and abs(rank_z) < 4.0
    )
    backend, device_str, dev_peak = _read_device_stats(jax)
    ru_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    rows.append(
        InferenceBenchmarkRow(
            area="inference",
            case="sbc_conjugate_normal",
            metric="chi2_pvalue",
            value=chi2_p,
            passed=sbc_passed,
            details=(
                f"wall_s={sbc_wall:.4f}; reps={n_reps}; bins={n_bins}; "
                f"max_ecdf_diff={ecdf_diff:.4f}; rank_mean_z={rank_z:.4f}; "
                f"backend={backend}; dev_peak_B={dev_peak}"
            ),
        )
    )
    details.append(
        {
            "case": "sbc_conjugate_normal",
            "wall_seconds": sbc_wall,
            "n_replications": n_reps,
            "n_posterior_draws": 15,
            "n_bins": n_bins,
            "chi2_pvalue": chi2_p,
            "max_ecdf_diff": ecdf_diff,
            "rank_mean_z": rank_z,
            "dtype": dtype,
            "backend": backend,
            "device": device_str,
            "ru_maxrss_kib": ru_kib,
            "device_peak_bytes": dev_peak,
            "passed": sbc_passed,
        }
    )

    provenance = current_provenance(
        config={
            "benchmark": "benchmarks.inference.suite",
            "seed": int(seed),
            "dtype": dtype,
            "quick": bool(quick),
        }
    )
    return {
        "provenance": provenance.to_dict(),
        "disclaimer": NON_CLINICAL_DISCLAIMER,
        "rows": rows,
        "details": details,
    }


def generate_rows(
    *,
    seed: int = 0,
    dtype: str = "float32",
    quick: bool = False,
) -> list[InferenceBenchmarkRow]:
    """Run inference benchmarks and return CSV summary rows."""

    return list(generate_report(seed=seed, dtype=dtype, quick=quick)["rows"])


def write_csv(
    rows: Iterable[InferenceBenchmarkRow], stream: object = sys.stdout
) -> None:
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
        help="Exit 1 if any inference benchmark row fails.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print JSON output with runtime provenance and throughput/memory details."
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Base PRNG seed.")
    parser.add_argument(
        "--dtype",
        choices=("float32", "float64"),
        default="float32",
        help="Target floating-point precision.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run reduced iteration counts for fast CI/smoke checks.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    report = generate_report(seed=args.seed, dtype=args.dtype, quick=args.quick)
    rows: list[InferenceBenchmarkRow] = report["rows"]
    if args.json:
        payload = {
            "provenance": report["provenance"],
            "disclaimer": report["disclaimer"],
            "rows": [asdict(row) for row in rows],
            "details": report["details"],
        }
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))
    else:
        write_csv(rows, sys.stdout)
    return int(args.check and (not rows or not all(row.passed for row in rows)))


if __name__ == "__main__":
    raise SystemExit(main())
