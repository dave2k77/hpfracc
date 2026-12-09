"""Synthetic NeuralFODE calibration with VI, HMC, and posterior predictive checks."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import hpfracc as hp


def linear_dynamics(
    t: jnp.ndarray,
    state: jnp.ndarray,
    params: dict[str, jnp.ndarray],
    *,
    rng_key: jnp.ndarray | None = None,
    inputs: jnp.ndarray | None = None,
) -> jnp.ndarray:
    del t, rng_key, inputs
    return params["rate"] * state


def main() -> None:
    ts = jnp.linspace(0.0, 1.0, 21, dtype=jnp.float32)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=0.75)
    model = hp.nn.NeuralFODE(dynamics=linear_dynamics, solver=solver)
    y0 = jnp.array([1.0], dtype=jnp.float32)
    noise_scale = 0.03

    clean = model(
        ts=ts, initial_state=y0, params={"rate": jnp.asarray(-0.8, dtype=jnp.float32)}
    ).latent_state
    obs = clean + noise_scale * jax.random.normal(
        jax.random.PRNGKey(0), clean.shape, dtype=jnp.float32
    )

    def log_post(params: dict[str, jnp.ndarray]) -> jnp.ndarray:
        prior = -0.5 * (params["rate"] / 2.0) ** 2
        pred = model(ts=ts, initial_state=y0, params=params).latent_state
        return prior + hp.prob.gaussian_log_likelihood(
            pred, obs, noise_scale=noise_scale
        )

    init_params = {"rate": jnp.asarray(-0.5, dtype=jnp.float32)}
    vi_res = hp.prob.fit_vi(
        log_post,
        init_params,
        rng_key=jax.random.PRNGKey(1),
        n_steps=350,
        n_mc_samples=16,
        n_posterior_samples=256,
        init_log_scale=-2.5,
    )
    hmc_res = hp.prob.sample_hmc(
        log_post,
        vi_res.loc,
        rng_key=jax.random.PRNGKey(2),
        n_samples=200,
        n_warmup=100,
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
        rng_key=jax.random.PRNGKey(3),
    )
    ppc = hp.prob.posterior_predictive_check(predictive, obs, nominal_coverage=0.9)
    print(
        {
            "vi_rate_mean": float(vi_res.loc["rate"]),
            "vi_rate_std": float(vi_res.scale["rate"]),
            "hmc_rate_mean": float(jnp.mean(flat_samples["rate"])),
            "hmc_rhat": float(hmc_res.rhat["rate"]),
            "ppc_coverage": ppc.empirical_coverage,
            "ppc_rmse": ppc.rmse,
        }
    )


if __name__ == "__main__":
    main()
