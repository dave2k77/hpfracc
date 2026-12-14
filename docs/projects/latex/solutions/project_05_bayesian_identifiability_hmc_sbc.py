"""Project 05 Reference Solution: Bayesian Identifiability, HMC & SBC.

Pure HPFRACC + JAX reference implementation demonstrating:
  [Part 1] Experiment A (unforced decay) vs. Experiment B (stepped drive) for
           joint (alpha, lambda) identifiability.
  [Part 2] Mean-field VI warm-start -> multi-chain HMC with unconstrained
           bijections and exact log-Jacobian + grid_calibrate_scalar baseline.
  [Part 3] Sample-based Posterior Predictive Check & empirical 90% coverage.
  [Part 4] Simulation-Based Calibration via cached HMCSampler(has_context).
  [Part 5] Reproducible ExperimentConfig manifest + verify_manifest & SVG plots.

Research software only under HPFRACC Domain Model Guardrails.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

import hpfracc as hp


def smooth_step(t: Any) -> Any:
    """Smooth sustained step u(t) approx 0.9 for t >= 1.2."""
    return 0.9 * jax.nn.sigmoid(12.0 * (t - 1.2))


def make_model_fn(stepped: bool):
    """Build scalar linear Caputo relaxation/forced dynamics."""

    def rhs(t, y, params, *, rng_key=None, inputs=None):
        del rng_key, inputs
        u = smooth_step(t) if stepped else 0.0
        return -params["lam"] * y + u

    return rhs


def infer_joint_posterior(
    ts: Any,
    obs: Any,
    *,
    stepped: bool,
    noise_scale: float,
    rng_key: Any,
) -> dict[str, Any]:
    """Run mean-field VI followed by warm-started HMC for (alpha, lam)."""
    dt = float(ts[1] - ts[0])
    y0 = jnp.asarray([1.0], dtype=jnp.float32)
    rhs = make_model_fn(stepped)
    k_vi, k_hmc, k_ppc = jax.random.split(rng_key, 3)

    def log_post(theta: dict[str, Any]) -> Any:
        eta_a = theta["eta_alpha"]
        eta_l = theta["eta_lam"]
        alpha = jax.nn.sigmoid(eta_a)
        lam = jnp.exp(eta_l)
        # Beta(2, 2) on alpha * sigmoid Jacobian => 2 log s(eta) + 2 log s(-eta)
        lp_alpha = 2.0 * jax.nn.log_sigmoid(eta_a) + 2.0 * jax.nn.log_sigmoid(
            -eta_a
        )
        # LogNormal(0, 0.6^2) on lambda => Normal(0, 0.6^2) on eta_lam
        lp_lam = -0.5 * (eta_l / 0.6) ** 2
        slv = hp.solvers.PredictorCorrector(
            dt=dt, order=alpha, weight_evaluation="stable"
        )
        pred = hp.solvers.simulate(
            model=rhs, ts=ts, solver=slv, initial_state=y0, params={"lam": lam}
        ).latent_state
        ll = hp.prob.gaussian_log_likelihood(pred, obs, noise_scale=noise_scale)
        return lp_alpha + lp_lam + ll

    init_theta = {
        "eta_alpha": jnp.asarray(0.4, dtype=jnp.float32),
        "eta_lam": jnp.asarray(-0.2, dtype=jnp.float32),
    }
    vi_res = hp.prob.fit_vi(
        log_post,
        init_theta,
        rng_key=k_vi,
        n_steps=250,
        n_mc_samples=8,
        learning_rate=0.03,
        init_log_scale=-2.0,
    )
    hmc_res = hp.prob.sample_hmc(
        log_post,
        vi_res.loc,
        rng_key=k_hmc,
        n_samples=180,
        n_warmup=100,
        n_chains=2,
        step_size=0.025,
        n_leapfrog=6,
    )
    flat = hp.prob.flatten_chains(hmc_res.samples)
    a_hmc = jax.nn.sigmoid(flat["eta_alpha"])
    l_hmc = jnp.exp(flat["eta_lam"])
    vi_samps = hp.prob.sample_vi(vi_res, rng_key=k_vi, n_samples=256)
    a_vi = jax.nn.sigmoid(vi_samps["eta_alpha"])
    l_vi = jnp.exp(vi_samps["eta_lam"])
    corr = float(jnp.corrcoef(jnp.stack([a_hmc, l_hmc]))[0, 1])

    # Scalar predictive check over joint posterior draws via NeuralFODE wrapper
    class _JointWrapper:
        def __call__(self, *, ts, initial_state, params, **kw):
            del kw
            slv = hp.solvers.PredictorCorrector(
                dt=float(ts[1] - ts[0]),
                order=jax.nn.sigmoid(params["eta_alpha"]),
                weight_evaluation="stable",
            )
            return hp.solvers.simulate(
                model=rhs,
                ts=ts,
                solver=slv,
                initial_state=initial_state,
                params={"lam": jnp.exp(params["eta_lam"])},
            )

    ppc_res = hp.prob.posterior_predictive_samples(
        _JointWrapper(),
        ts=ts,
        initial_state=y0,
        param_samples=flat,
        interval_mass=0.90,
        observation_noise_scale=noise_scale,
        rng_key=k_ppc,
    )
    ppc = hp.prob.posterior_predictive_check(
        ppc_res, obs, nominal_coverage=0.90
    )
    usum = hp.metrics.uncertainty_summary(
        ppc_res.mean, ppc_res.lower, ppc_res.upper, obs, nominal_coverage=0.90
    )

    return {
        "alpha_mean": float(jnp.mean(a_hmc)),
        "alpha_sd_hmc": float(jnp.std(a_hmc)),
        "alpha_sd_vi": float(jnp.std(a_vi)),
        "lam_mean": float(jnp.mean(l_hmc)),
        "lam_sd_hmc": float(jnp.std(l_hmc)),
        "lam_sd_vi": float(jnp.std(l_vi)),
        "corr_alpha_lam": corr,
        "rhat_max": float(
            max(
                float(hmc_res.rhat["eta_alpha"]),
                float(hmc_res.rhat["eta_lam"]),
            )
        ),
        "ess_min": float(
            min(float(hmc_res.ess["eta_alpha"]), float(hmc_res.ess["eta_lam"]))
        ),
        "n_divergences": hmc_res.n_divergences,
        "ppc_coverage": ppc.empirical_coverage,
        "ppc_rmse": ppc.rmse,
        "ppc_width": ppc.mean_interval_width,
        "winkler": usum.winkler_score,
        "a_samples": a_hmc,
        "ppc_obj": ppc_res,
    }


def run_project(output_dir: Path) -> dict[str, Any]:
    """Execute all five parts of Project 05 and return quantitative summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    k_obs, k_a, k_b, k_sbc = jax.random.split(jax.random.PRNGKey(505), 4)

    ts = jnp.linspace(0.0, 3.0, 49, dtype=jnp.float32)
    dt = float(ts[1] - ts[0])
    y0 = jnp.asarray([1.0], dtype=jnp.float32)
    alpha_true, lam_true, noise_scale = 0.72, 1.10, 0.025

    slv_true = hp.solvers.PredictorCorrector(
        dt=dt, order=jnp.asarray(alpha_true, dtype=jnp.float32)
    )
    obs_a = (
        hp.solvers.simulate(
            model=make_model_fn(False),
            ts=ts,
            solver=slv_true,
            initial_state=y0,
            params={"lam": jnp.asarray(lam_true, dtype=jnp.float32)},
        ).latent_state
        + noise_scale * jax.random.normal(k_obs, (49, 1), dtype=jnp.float32)
    )
    obs_b = (
        hp.solvers.simulate(
            model=make_model_fn(True),
            ts=ts,
            solver=slv_true,
            initial_state=y0,
            params={"lam": jnp.asarray(lam_true, dtype=jnp.float32)},
        ).latent_state
        + noise_scale * jax.random.normal(k_obs, (49, 1), dtype=jnp.float32)
    )

    # [Part 1 & Part 2] Experiment A vs. Experiment B VI + HMC comparison
    res_a = infer_joint_posterior(
        ts, obs_a, stepped=False, noise_scale=noise_scale, rng_key=k_a
    )
    res_b = infer_joint_posterior(
        ts, obs_b, stepped=True, noise_scale=noise_scale, rng_key=k_b
    )

    print(
        "[Part 1-2] Identifiability Design (Exp A Unforced vs. B Stepped):"
    )
    for lbl, r in (("Exp A (unforced)", res_a), ("Exp B (stepped) ", res_b)):
        vi_ratio = r["alpha_sd_vi"] / max(r["alpha_sd_hmc"], 1e-8)
        print(
            f"  {lbl}: alpha={r['alpha_mean']:.4f}+/-{r['alpha_sd_hmc']:.4f} "
            f"(VI/HMC sd={vi_ratio:.2f}) | lam={r['lam_mean']:.4f}+/-"
            f"{r['lam_sd_hmc']:.4f} | rho={r['corr_alpha_lam']:+.3f} | "
            f"rhat={r['rhat_max']:.3f} | ess={r['ess_min']:.1f} | "
            f"div={r['n_divergences']}"
        )

    # Scalar grid baseline with fixed alpha=0.72 on Experiment B
    grid_res = hp.prob.grid_calibrate_scalar(
        hp.nn.NeuralFODE(make_model_fn(True), slv_true),
        ts=ts,
        initial_state=y0,
        observations=obs_b,
        parameter_name="lam",
        parameter_grid=jnp.linspace(0.6, 1.6, 81, dtype=jnp.float32),
        noise_scale=noise_scale,
    )
    grid_mean = float(
        jnp.sum(grid_res.parameter_grid * grid_res.posterior_weights)
    )
    print(
        f"  Grid baseline (fixed alpha=0.72): map_lam="
        f"{float(grid_res.best_params['lam']):.4f} | mean={grid_mean:.4f}"
    )

    # [Part 3] Posterior Predictive Check summary
    print(
        f"\n[Part 3] Exp B PPC (90% target): cov={res_b['ppc_coverage']:.3f} | "
        f"rmse={res_b['ppc_rmse']:.4f} | width={res_b['ppc_width']:.4f}"
    )

    # [Part 4] Simulation-Based Calibration (SBC) with cached HMCSampler
    ts_sbc = jnp.linspace(0.0, 2.0, 25, dtype=jnp.float32)
    dt_sbc = float(ts_sbc[1] - ts_sbc[0])
    slv_sbc = hp.solvers.PredictorCorrector(
        dt=dt_sbc, order=jnp.asarray(0.75, dtype=jnp.float32)
    )
    sigma_sbc = 0.05

    def sbc_rhs(t, y, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return -jnp.exp(params["eta"]) * y + 0.25

    def sbc_prior(key):
        return {"eta": 0.4 * jax.random.normal(key, (), dtype=jnp.float32)}

    def sbc_sim(theta, key):
        tr = hp.solvers.simulate(
            model=sbc_rhs,
            ts=ts_sbc,
            solver=slv_sbc,
            initial_state=y0,
            params=theta,
        ).latent_state
        noise = jax.random.normal(key, tr.shape, dtype=jnp.float32)
        return tr + sigma_sbc * noise

    def sbc_log_post(theta, observed):
        lp = -0.5 * (theta["eta"] / 0.4) ** 2
        pred = hp.solvers.simulate(
            model=sbc_rhs,
            ts=ts_sbc,
            solver=slv_sbc,
            initial_state=y0,
            params=theta,
        ).latent_state
        return lp + hp.prob.gaussian_log_likelihood(
            pred, observed, noise_scale=sigma_sbc
        )

    sampler = hp.prob.HMCSampler(
        sbc_log_post,
        step_size=0.05,
        n_leapfrog=5,
        target_accept=0.75,
        has_context=True,
    )

    def sbc_infer(observed, key):
        res = sampler.sample(
            {"eta": jnp.asarray(0.0, dtype=jnp.float32)},
            rng_key=key,
            n_samples=100,
            n_warmup=80,
            n_chains=2,
            context=observed,
        )
        return hp.prob.flatten_chains(res.samples)

    sbc = hp.prob.simulation_based_calibration(
        sbc_prior,
        sbc_sim,
        sbc_infer,
        rng_key=k_sbc,
        n_replications=24,
        n_bins=6,
    )
    print(
        f"\n[Part 4] SBC (24 reps, 6 bins): chi2={float(sbc.chi2_stat[0]):.3f}"
        f" | p={float(sbc.chi2_pvalue[0]):.4f} | "
        f"ecdf_diff={float(sbc.max_ecdf_diff[0]):.3f} | "
        f"rank_z={float(sbc.rank_mean_z[0]):+.3f}"
    )

    # [Part 5] Reproducible ExperimentConfig manifest + SVG exports
    exp_dir = output_dir / "manifest_run"
    cfg = hp.config.ExperimentConfig(
        name="project_05_probabilistic_hmc",
        workflow="probabilistic_vi_hmc",
        seed=505,
        parameters={"n_steps": 33, "vi_steps": 180, "hmc_samples": 120},
        solver_config={"dtype": "float32", "order": 0.72},
    )
    manifest = hp.config.run_experiment(
        cfg, output_dir=exp_dir, write_plots=True
    )
    mcheck = hp.config.verify_manifest(exp_dir / "manifest.json")

    prov = hp.config.current_provenance(
        config={"project": "project_05_bayesian_identifiability_hmc_sbc"}
    )
    hp.viz.plot_posterior(
        res_b["a_samples"],
        reference_value=alpha_true,
        title="Experiment B Posterior for Fractional Order alpha",
        xlabel="alpha",
        provenance=prov,
    ).save(output_dir / "p05_alpha_posterior.svg")

    ppc_b = res_b["ppc_obj"]
    hp.viz.plot_trajectory(
        ts,
        jnp.stack([ppc_b.mean[:, 0], obs_b[:, 0]], axis=-1),
        labels=["Posterior Predictive Mean", "Noisy Observations"],
        lower=ppc_b.lower[:, 0],
        upper=ppc_b.upper[:, 0],
        title="Experiment B Posterior Predictive 90% Credible Envelope",
        provenance=prov,
    ).save(output_dir / "p05_ppc_envelope.svg")

    print(
        f"\n[Part 5] Manifest SHA-256={manifest.config_sha256[:16]} | "
        f"verify_manifest valid={mcheck['valid']}"
    )

    skip_keys = ("a_samples", "ppc_obj")
    summary = {
        "exp_a": {k: v for k, v in res_a.items() if k not in skip_keys},
        "exp_b": {k: v for k, v in res_b.items() if k not in skip_keys},
        "grid_map_lam": float(grid_res.best_params["lam"]),
        "sbc": {
            "chi2_stat": float(sbc.chi2_stat[0]),
            "chi2_pvalue": float(sbc.chi2_pvalue[0]),
            "max_ecdf_diff": float(sbc.max_ecdf_diff[0]),
            "rank_mean_z": float(sbc.rank_mean_z[0]),
        },
        "manifest_valid": bool(mcheck["valid"]),
    }
    (output_dir / "p05_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run HPFRACC Project 05 reference solution."
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    if args.output_dir is None:
        with tempfile.TemporaryDirectory(prefix="hpfracc_p05_") as tmp:
            run_project(Path(tmp))
    else:
        run_project(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
