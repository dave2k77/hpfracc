"""Integration round trips connecting hp.nn, hp.train, checkpoints, and hp.prob."""

from __future__ import annotations

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import hpfracc as hp  # noqa: E402 -- optional backend guard


def _linear_drift(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return params["rate"] * state


def _constant_diffusion(t, state, params, *, rng_key=None, inputs=None):
    del t, state, rng_key, inputs
    return params["sigma"]


def test_fode_train_checkpoint_vi_hmc_ppc_roundtrip(tmp_path, enable_x64) -> None:
    ts = jnp.linspace(0.0, 1.0, 21, dtype=jnp.float64)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=0.75)
    model = hp.nn.NeuralFODE(dynamics=_linear_drift, solver=solver)
    y0 = jnp.array([1.0], dtype=jnp.float64)
    truth = {"rate": jnp.asarray(-0.8, dtype=jnp.float64)}
    noise_scale = 0.03

    clean = model(ts=ts, initial_state=y0, params=truth).latent_state
    noise = noise_scale * jax.random.normal(
        jax.random.PRNGKey(101), clean.shape, dtype=jnp.float64
    )
    noisy_obs = clean + noise

    fit_res = hp.train.Trainer(
        lambda p: hp.train.trajectory_loss(
            model, ts=ts, initial_state=y0, params=p, target=noisy_obs
        ),
        hp.train.adam(0.05),
        jit=True,
    ).fit({"rate": jnp.asarray(-0.2, dtype=jnp.float64)}, n_steps=45)

    ckpt_path = tmp_path / "fode_fit.npz"
    hp.train.save_checkpoint(
        ckpt_path,
        fit_res.params,
        opt_state=fit_res.opt_state,
        step=fit_res.n_steps,
        loss=fit_res.loss_history[-1],
    )
    loaded = hp.train.load_checkpoint(ckpt_path)

    def log_post(params):
        prior = -0.5 * (params["rate"] / 2.0) ** 2
        pred = model(ts=ts, initial_state=y0, params=params).latent_state
        like = hp.prob.gaussian_log_likelihood(pred, noisy_obs, noise_scale=noise_scale)
        return prior + like

    vi_res = hp.prob.fit_vi(
        log_post,
        loaded.params,
        rng_key=jax.random.PRNGKey(2),
        n_steps=200,
        n_mc_samples=8,
        n_posterior_samples=128,
        learning_rate=2e-2,
        init_log_scale=-2.5,
    )
    assert abs(float(vi_res.loc["rate"]) - (-0.8)) < 0.08

    hmc_res = hp.prob.sample_hmc(
        log_post,
        loaded.params,
        rng_key=jax.random.PRNGKey(5),
        n_samples=80,
        n_warmup=60,
        n_chains=2,
        step_size=0.03,
        n_leapfrog=5,
    )
    assert hmc_res.n_divergences == 0
    assert float(hmc_res.rhat["rate"]) < 1.05
    flat_hmc = hp.prob.flatten_chains(hmc_res.samples)
    assert abs(float(jnp.mean(flat_hmc["rate"])) - (-0.8)) < 0.08

    pred_res = hp.prob.posterior_predictive_samples(
        model,
        ts=ts,
        initial_state=y0,
        param_samples=flat_hmc,
        interval_mass=0.9,
        observation_noise_scale=noise_scale,
        rng_key=jax.random.PRNGKey(8),
    )
    assert pred_res.trajectories.shape == (160, 21, 1)
    assert pred_res.mean.shape == (21, 1)

    ppc_noisy = hp.prob.posterior_predictive_check(
        pred_res, noisy_obs, nominal_coverage=0.9
    )
    ppc_clean = hp.prob.posterior_predictive_check(
        pred_res, clean, nominal_coverage=0.9
    )
    assert ppc_noisy.empirical_coverage >= 0.7
    assert ppc_clean.rmse < 0.05
    assert ppc_noisy.mean_interval_width > 0.0

    for obj in (vi_res, hmc_res, pred_res, ppc_noisy):
        json.dumps(obj.to_dict(), allow_nan=False)


def test_fsde_train_and_stochastic_posterior_predictive_roundtrip(enable_x64) -> None:
    ts = jnp.linspace(0.0, 0.6, 25, dtype=jnp.float64)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=0.8)
    fsde = hp.nn.NeuralFSDE(
        drift=_linear_drift, diffusion=_constant_diffusion, solver=solver
    )
    y0 = jnp.asarray(1.0, dtype=jnp.float64)
    truth = {
        "rate": jnp.asarray(-0.9, dtype=jnp.float64),
        "sigma": jnp.asarray(0.3, dtype=jnp.float64),
    }
    ref = fsde.ensemble(
        ts=ts,
        initial_state=y0,
        params=truth,
        rng_key=jax.random.PRNGKey(0),
        n_trajectories=256,
    ).latent_state
    target_mean = jnp.mean(ref, axis=1)
    target_var = jnp.var(ref, axis=1)

    fit_res = hp.train.Trainer(
        lambda p, k: hp.train.ensemble_moment_loss(
            fsde,
            ts=ts,
            initial_state=y0,
            params=p,
            target_mean=target_mean,
            target_var=target_var,
            rng_key=k,
            n_trajectories=64,
            var_weight=2.0,
        ),
        hp.train.adam(0.05),
        jit=True,
        stochastic=True,
    ).fit(
        {
            "rate": jnp.asarray(-0.2, dtype=jnp.float64),
            "sigma": jnp.asarray(0.1, dtype=jnp.float64),
        },
        n_steps=40,
        rng_key=jax.random.PRNGKey(4),
    )

    k1, k2 = jax.random.split(jax.random.PRNGKey(15), 2)
    param_draws = {
        "rate": fit_res.params["rate"]
        + 0.03 * jax.random.normal(k1, (32,), dtype=jnp.float64),
        "sigma": jnp.maximum(
            0.05,
            fit_res.params["sigma"]
            + 0.02 * jax.random.normal(k2, (32,), dtype=jnp.float64),
        ),
    }
    pred = hp.prob.posterior_predictive_samples(
        fsde,
        ts=ts,
        initial_state=y0,
        param_samples=param_draws,
        interval_mass=0.9,
        stochastic=True,
        rng_key=jax.random.PRNGKey(22),
    )
    assert pred.trajectories.shape == (32, 25)
    assert pred.mean.shape == (25,)
    ppc = hp.prob.posterior_predictive_check(pred, target_mean, nominal_coverage=0.9)
    assert ppc.empirical_coverage >= 0.8
    assert ppc.rmse < 0.15
    assert ppc.mean_interval_width > 0.0
    json.dumps(ppc.to_dict(), allow_nan=False)


def test_controlled_fode_simulation_based_calibration(enable_x64) -> None:
    ts = jnp.linspace(0.0, 0.6, 13, dtype=jnp.float64)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=0.75)
    model = hp.nn.NeuralFODE(dynamics=_linear_drift, solver=solver)
    y0 = jnp.array([1.0], dtype=jnp.float64)
    prior_mean, prior_std = -0.7, 0.25
    noise_scale = 0.08

    def prior_sample(key):
        rate = prior_mean + prior_std * jax.random.normal(key, (), dtype=jnp.float64)
        return {"rate": rate}

    def simulate_obs(params, key):
        traj = model(ts=ts, initial_state=y0, params=params).latent_state
        return traj + noise_scale * jax.random.normal(
            key, traj.shape, dtype=jnp.float64
        )

    def log_post(params, obs):
        lp_prior = -0.5 * ((params["rate"] - prior_mean) / prior_std) ** 2
        pred = model(ts=ts, initial_state=y0, params=params).latent_state
        return lp_prior + hp.prob.gaussian_log_likelihood(
            pred, obs, noise_scale=noise_scale
        )

    sampler = hp.prob.HMCSampler(
        log_post,
        step_size=0.05,
        n_leapfrog=5,
        target_accept=0.75,
        adapt_step_size=True,
        has_context=True,
    )

    def infer_draws(obs, key):
        res = sampler.sample(
            {"rate": jnp.asarray(prior_mean, dtype=jnp.float64)},
            rng_key=key,
            n_warmup=45,
            n_samples=23,
            n_chains=1,
            thin=2,
            init_jitter=0.05,
            context=obs,
        )
        return hp.prob.flatten_chains(res.samples)

    sbc = hp.prob.simulation_based_calibration(
        prior_sample,
        simulate_obs,
        infer_draws,
        rng_key=jax.random.PRNGKey(33),
        n_replications=32,
        n_bins=8,
    )
    assert sbc.ranks.shape == (32, 1)
    assert float(sbc.chi2_pvalue[0]) > 0.01
    assert abs(float(sbc.rank_mean_z[0])) < 3.0
    assert np.all(np.isfinite(np.asarray(sbc.chi2_stat)))
    json.dumps(sbc.to_dict(), allow_nan=False)
