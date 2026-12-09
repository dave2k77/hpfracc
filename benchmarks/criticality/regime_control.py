"""Model-relative regime-control and criticality metric benchmarks."""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

import hpfracc as hp


@dataclass(frozen=True, slots=True)
class CriticalityBenchmarkRow:
    """One benchmark row matching the aggregate CSV report convention."""

    area: str
    case: str
    metric: str
    value: float
    passed: bool
    details: str


def _simulate_branching_series(
    branching_param: float,
    *,
    n_time: int = 1200,
    immigration_rate: float = 2.0,
    seed: int = 0,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    counts = np.zeros(n_time, dtype=np.float64)
    counts[0] = rng.poisson(
        immigration_rate / max(1.0 - min(branching_param, 0.98), 0.1)
    )
    # Cap length smoothly if supercritical would overflow float64; keep series finite
    for t in range(1, n_time):
        lam = min(branching_param * counts[t - 1] + immigration_rate, 1e8)
        counts[t] = float(rng.poisson(lam))
    return counts


def generate_rows() -> list[CriticalityBenchmarkRow]:
    """Run controlled regime, spectral, DFA, and branching-avalanche benchmarks."""

    rows: list[CriticalityBenchmarkRow] = []

    # 1. PhantomBrain regime control across default presets
    conn = hp.brain.random_modular(
        12,
        n_modules=3,
        rng_key=jax.random.PRNGKey(0),
        target_spectral_radius=1.0,
    )
    node = hp.brain.FractionalWilsonCowan(connectivity=conn)
    lead = hp.observe.LinearLeadField.synthetic(6, 12, rng_key=jax.random.PRNGKey(1))
    phantom = hp.brain.PhantomBrain(connectome=conn, node_model=node, observation=lead)
    ts = jnp.linspace(0.0, 20.0, 401, dtype=jnp.float32)

    regime_stats: dict[str, dict[str, float]] = {}
    for spec in hp.data.default_regime_specs():
        alpha = float(spec.order if spec.order is not None else 0.8)
        solver = hp.solvers.PredictorCorrector(
            dt=0.05, order=jnp.asarray(alpha, dtype=jnp.float32)
        )
        y0 = phantom.initial_state(e0=spec.initial_e, i0=spec.initial_i)
        sim = phantom.simulate(
            ts=ts, solver=solver, initial_state=y0, params=spec.params
        )
        tail = sim.simulation.latent_state[100:, :, 0]
        eig = float(
            np.max(
                np.real(
                    np.linalg.eigvals(
                        np.asarray(
                            node.jacobian(sim.simulation.latent_state[-1], spec.params)
                        )
                    )
                )
            )
        )
        regime_stats[spec.name] = {
            "mean_e": float(jnp.mean(tail)),
            "std_e": float(jnp.std(tail)),
            "max_eig": eig,
        }

    sub, near, sup = (
        regime_stats["subcritical"],
        regime_stats["near_critical"],
        regime_stats["supercritical"],
    )
    regime_ok = (
        sub["mean_e"] < near["mean_e"] < sup["mean_e"]
        and sub["std_e"] < near["std_e"] < sup["std_e"]
        and sub["max_eig"] < 0.0 < sup["max_eig"]
    )
    rows.append(
        CriticalityBenchmarkRow(
            area="criticality",
            case="regime_control_activity",
            metric="mean_E_spread",
            value=sup["mean_e"] - sub["mean_e"],
            passed=regime_ok,
            details=(
                f"mean_E={sub['mean_e']:.4f}|{near['mean_e']:.4f}|{sup['mean_e']:.4f}; "
                f"std_E={sub['std_e']:.4f}|{near['std_e']:.4f}|{sup['std_e']:.4f}; "
                f"eig={sub['max_eig']:.4f}|{near['max_eig']:.4f}|{sup['max_eig']:.4f}"
            ),
        )
    )

    # 2. Fractional-order spectral slope: D_C^alpha y = xi => P(f) ~ f^(-2*alpha)
    dt_spec = 0.02
    ts_spec = jnp.arange(1024, dtype=jnp.float32) * dt_spec

    def _zero_drift(t, y, p, *, rng_key=None, inputs=None):
        del t, p, rng_key, inputs
        return jnp.zeros_like(y)

    def _unit_diff(t, y, p, *, rng_key=None, inputs=None):
        del t, p, rng_key, inputs
        return jnp.ones_like(y)

    slopes: list[float] = []
    alphas = (0.6, 0.75, 0.9)
    for idx, alpha_val in enumerate(alphas):
        solver_s = hp.solvers.PredictorCorrector(
            dt=dt_spec, order=jnp.asarray(alpha_val, dtype=jnp.float32)
        )
        ens = hp.prob.simulate_stochastic_ensemble(
            model=_zero_drift,
            diffusion=_unit_diff,
            ts=ts_spec,
            solver=solver_s,
            initial_state=jnp.zeros((1,), dtype=jnp.float32),
            params={},
            rng_key=jax.random.PRNGKey(10 + idx),
            n_trajectories=4,
        ).latent_state[:, :, 0]
        est = hp.metrics.psd_slope(ens, dt=dt_spec, fmin=0.5, fmax=15.0)
        assert est.valid and est.point is not None
        slopes.append(float(est.point))

    slope_errs = [abs(s - (-2.0 * a)) for s, a in zip(slopes, alphas, strict=True)]
    spec_ok = slopes[0] > slopes[1] > slopes[2] and max(slope_errs) < 0.45
    rows.append(
        CriticalityBenchmarkRow(
            area="criticality",
            case="spectral_slope_order_control",
            metric="max_slope_abs_error",
            value=max(slope_errs),
            passed=spec_ok,
            details=(
                f"alphas={alphas}; slopes={[round(s, 3) for s in slopes]}; "
                f"expected={[round(-2.0 * a, 3) for a in alphas]}"
            ),
        )
    )

    # 3. DFA exponent separation between white noise (~0.5) and Brownian walk (~1.5)
    white = jax.random.normal(jax.random.PRNGKey(5), (1024, 4), dtype=jnp.float32)
    brownian = jnp.cumsum(white, axis=0)
    dfa_white = hp.metrics.dfa_exponent(white)
    dfa_brown = hp.metrics.dfa_exponent(brownian)
    dfa_ok = (
        dfa_white.valid
        and dfa_brown.valid
        and dfa_white.point is not None
        and dfa_brown.point is not None
        and 0.3 < dfa_white.point < 0.7
        and 1.25 < dfa_brown.point < 1.75
        and dfa_brown.point > dfa_white.point + 0.6
    )
    rows.append(
        CriticalityBenchmarkRow(
            area="criticality",
            case="dfa_correlation_control",
            metric="dfa_exponent_gap",
            value=(dfa_brown.point or 0.0) - (dfa_white.point or 0.0),
            passed=bool(dfa_ok),
            details=f"white={dfa_white.point:.4f}; brownian={dfa_brown.point:.4f}",
        )
    )

    # 4. Branching ratio control + avalanche power-law check + constant-signal guard
    b_sub = hp.metrics.branching_ratio(
        _simulate_branching_series(0.6, seed=20), mode="ols"
    )
    b_near = hp.metrics.branching_ratio(
        _simulate_branching_series(0.95, seed=21), mode="ols"
    )
    b_sup = hp.metrics.branching_ratio(
        _simulate_branching_series(1.05, n_time=120, seed=22), mode="ols"
    )
    av_src = jax.random.normal(jax.random.PRNGKey(30), (1500, 6), dtype=jnp.float32)
    av_est = hp.metrics.avalanche_metrics(av_src, threshold_sd=1.4, min_avalanches=10)
    const_rep = hp.metrics.criticality.report(
        jnp.zeros((64, 4), dtype=jnp.float32), dt=0.05
    )

    const_all_invalid = all(not est.valid for est in const_rep.estimates.values())
    branch_ok = (
        b_sub.valid
        and b_near.valid
        and b_sup.valid
        and b_sub.point is not None
        and b_near.point is not None
        and b_sup.point is not None
        and b_sub.point < b_near.point < b_sup.point
        and abs(b_sub.point - 0.6) < 0.12
        and abs(b_near.point - 0.95) < 0.12
        and av_est.valid
        and av_est.point is not None
        and 1.0 < av_est.point < 4.5
        and const_all_invalid
    )
    rows.append(
        CriticalityBenchmarkRow(
            area="criticality",
            case="branching_and_avalanche_control",
            metric="branching_spread",
            value=(b_sup.point or 0.0) - (b_sub.point or 0.0),
            passed=bool(branch_ok),
            details=(
                f"branching={b_sub.point:.3f}|{b_near.point:.3f}|{b_sup.point:.3f}; "
                f"avalanche_tau={av_est.point:.3f}; "
                f"const_all_invalid={const_all_invalid}"
            ),
        )
    )

    return rows


def write_csv(
    rows: Iterable[CriticalityBenchmarkRow], stream: object = sys.stdout
) -> None:
    """Write benchmark rows as CSV."""

    writer = csv.DictWriter(
        stream,
        fieldnames=["area", "case", "metric", "value", "passed", "details"],
    )
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                "area": row.area,
                "case": row.case,
                "metric": row.metric,
                "value": row.value,
                "passed": row.passed,
                "details": row.details,
            }
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 if any criticality benchmark row fails.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    rows = generate_rows()
    write_csv(rows, sys.stdout)
    return int(args.check and (not rows or not all(row.passed for row in rows)))


if __name__ == "__main__":
    raise SystemExit(main())
