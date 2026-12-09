"""Unit tests for Phase B hp.prob VI, HMC, diagnostics, PPC, and SBC."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import hpfracc as hp  # noqa: E402 -- optional backend guard


def test_vi_and_hmc_closed_form_diagonal_normal_posterior(enable_x64) -> None:
    prior_std = 2.0
    obs_std = jnp.array([0.4, 0.25], dtype=jnp.float64)
    obs = jnp.array([1.2, -0.7], dtype=jnp.float64)

    prior_prec = 1.0 / (prior_std**2)
    obs_prec = 1.0 / (obs_std**2)
    post_var = 1.0 / (prior_prec + obs_prec)
    exact_std = jnp.sqrt(post_var)
    exact_mean = post_var * (obs * obs_prec)

    def log_prob(params):
        z = jnp.concatenate([params["z0"][None], params["z1"][None]])
        lp_prior = -0.5 * jnp.sum((z / prior_std) ** 2)
        lp_like = -0.5 * jnp.sum(((obs - z) / obs_std) ** 2)
        return lp_prior + lp_like

    init = {
        "z0": jnp.asarray(0.0, dtype=jnp.float64),
        "z1": jnp.asarray(0.0, dtype=jnp.float64),
    }

    vi_res = hp.prob.fit_vi(
        log_prob,
        init,
        rng_key=jax.random.PRNGKey(42),
        n_steps=450,
        n_mc_samples=16,
        n_posterior_samples=512,
        learning_rate=3e-2,
    )
    assert vi_res.elbo_history[-1] > vi_res.elbo_history[0]
    assert not vi_res.stopped_early
    vi_mean = jnp.array([vi_res.loc["z0"], vi_res.loc["z1"]])
    vi_std = jnp.array([vi_res.scale["z0"], vi_res.scale["z1"]])
    np.testing.assert_allclose(vi_mean, exact_mean, atol=0.02)
    np.testing.assert_allclose(vi_std, exact_std, atol=0.03)

    resampled = hp.prob.sample_vi(
        vi_res, rng_key=jax.random.PRNGKey(99), n_samples=4000
    )
    resamp_vec = jnp.stack([resampled["z0"], resampled["z1"]], axis=-1)
    np.testing.assert_allclose(jnp.mean(resamp_vec, axis=0), vi_mean, atol=0.03)
    np.testing.assert_allclose(jnp.std(resamp_vec, axis=0), vi_std, atol=0.03)
    json.dumps(vi_res.to_dict(), allow_nan=False)

    mcmc_res = hp.prob.sample_hmc(
        log_prob,
        init,
        rng_key=jax.random.PRNGKey(7),
        n_samples=600,
        n_warmup=250,
        n_chains=3,
        step_size=0.1,
        n_leapfrog=6,
    )
    assert mcmc_res.n_divergences == 0
    assert mcmc_res.accept_rate > 0.4
    assert mcmc_res.rhat is not None and mcmc_res.ess is not None
    assert float(mcmc_res.rhat["z0"]) < 1.05
    assert float(mcmc_res.rhat["z1"]) < 1.05
    assert float(mcmc_res.ess["z0"]) > 100.0
    assert float(mcmc_res.ess["z1"]) > 100.0

    flat = hp.prob.flatten_chains(mcmc_res.samples)
    flat_vec = jnp.stack([flat["z0"], flat["z1"]], axis=-1)
    np.testing.assert_allclose(jnp.mean(flat_vec, axis=0), exact_mean, atol=0.05)
    np.testing.assert_allclose(jnp.std(flat_vec, axis=0), exact_std, atol=0.06)
    json.dumps(mcmc_res.to_dict(), allow_nan=False)


def test_hmc_covariance_vs_mean_field_vi_precision(enable_x64) -> None:
    mean = jnp.array([1.5, -1.0], dtype=jnp.float64)
    prec = jnp.array([[5.0, -3.0], [-3.0, 4.0]], dtype=jnp.float64)
    cov = jnp.linalg.inv(prec)
    mf_std = 1.0 / jnp.sqrt(jnp.diag(prec))

    def log_prob(theta):
        diff = theta - mean
        return -0.5 * jnp.einsum("i,ij,j->", diff, prec, diff, precision="highest")

    init = jnp.zeros(2, dtype=jnp.float64)
    mcmc_res = hp.prob.sample_hmc(
        log_prob,
        init,
        rng_key=jax.random.PRNGKey(11),
        n_samples=800,
        n_warmup=300,
        n_chains=4,
        step_size=0.1,
        n_leapfrog=7,
        target_accept=0.8,
    )
    assert mcmc_res.n_divergences == 0
    assert float(jnp.max(mcmc_res.rhat)) < 1.05
    flat = np.asarray(hp.prob.flatten_chains(mcmc_res.samples))
    np.testing.assert_allclose(np.mean(flat, axis=0), np.asarray(mean), atol=0.08)
    np.testing.assert_allclose(np.cov(flat, rowvar=False), np.asarray(cov), atol=0.08)

    vi_res = hp.prob.fit_vi(
        log_prob,
        init,
        rng_key=jax.random.PRNGKey(19),
        n_steps=500,
        n_mc_samples=16,
        n_posterior_samples=256,
        learning_rate=3e-2,
    )
    np.testing.assert_allclose(vi_res.loc, mean, atol=0.03)
    np.testing.assert_allclose(vi_res.scale, mf_std, atol=0.04)


def test_vi_and_hmc_preserve_float32_under_x64(enable_x64) -> None:
    init_f32 = {
        "a": jnp.asarray(0.0, dtype=jnp.float32),
        "b": jnp.zeros(2, dtype=jnp.float32),
    }

    def lp_f32(p):
        return -0.5 * (p["a"] ** 2 + jnp.sum(p["b"] ** 2))

    vi_res = hp.prob.fit_vi(
        lp_f32,
        init_f32,
        rng_key=jax.random.key(0),
        n_steps=20,
        n_mc_samples=4,
        n_posterior_samples=16,
    )
    assert vi_res.loc["a"].dtype == jnp.float32
    assert vi_res.scale["b"].dtype == jnp.float32
    assert vi_res.samples["a"].dtype == jnp.float32
    assert vi_res.samples["b"].dtype == jnp.float32

    hmc_res = hp.prob.sample_hmc(
        lp_f32,
        init_f32,
        rng_key=jax.random.key(1),
        n_samples=12,
        n_warmup=10,
        n_chains=2,
        step_size=0.2,
    )
    assert hmc_res.samples["a"].dtype == jnp.float32
    assert hmc_res.samples["b"].dtype == jnp.float32
    assert hmc_res.log_probs.dtype == jnp.float32


def test_diagnostics_edge_cases_divergences_and_guards(enable_x64) -> None:
    # Degenerate constant chains for split_rhat and effective_sample_size
    identical = jnp.ones((2, 8, 2), dtype=jnp.float64)
    r_ident = hp.prob.split_rhat(identical)
    ess_ident = hp.prob.effective_sample_size(identical)
    np.testing.assert_allclose(r_ident, np.ones((2,)))
    assert jnp.all(jnp.isnan(ess_ident))

    separated = jnp.stack(
        [jnp.zeros((8,), dtype=jnp.float64), jnp.ones((8,), dtype=jnp.float64)]
    )
    assert jnp.isinf(hp.prob.split_rhat(separated))

    short = jnp.ones((2, 3), dtype=jnp.float64)
    assert jnp.isnan(hp.prob.split_rhat(short))
    assert jnp.isnan(hp.prob.effective_sample_size(short))

    # Half-space barrier triggers divergences without corrupting finite chain state
    def barrier_lp(x):
        return jnp.where(x > 0.0, -0.5 * ((x - 0.15) / 0.1) ** 2, -jnp.inf)

    div_res = hp.prob.sample_hmc(
        barrier_lp,
        jnp.asarray(0.25, dtype=jnp.float64),
        rng_key=jax.random.PRNGKey(3),
        n_samples=40,
        n_warmup=0,
        n_chains=1,
        step_size=0.5,
        n_leapfrog=5,
        adapt_step_size=False,
        init_jitter=0.0,
    )
    assert div_res.n_divergences > 0
    assert div_res.warnings
    assert jnp.all(jnp.isfinite(div_res.samples))
    assert jnp.all(div_res.samples > 0.0)

    # Validation guards
    with pytest.raises(ValueError, match="non-empty"):
        hp.prob.fit_vi(lambda p: 0.0, {}, rng_key=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="real numeric"):
        hp.prob.sample_hmc(
            lambda p: 0.0,
            {"z": jnp.asarray(1.0 + 2.0j)},
            rng_key=jax.random.PRNGKey(0),
        )
    sampler_ctx = hp.prob.HMCSampler(lambda p, y: -0.5 * (p - y) ** 2, has_context=True)
    with pytest.raises(ValueError, match="context"):
        sampler_ctx.sample(jnp.asarray(0.0), rng_key=jax.random.PRNGKey(0))
    sampler_no_ctx = hp.prob.HMCSampler(lambda p: -0.5 * p**2, has_context=False)
    with pytest.raises(ValueError, match="context"):
        sampler_no_ctx.sample(
            jnp.asarray(0.0), rng_key=jax.random.PRNGKey(0), context=jnp.asarray(1.0)
        )


def test_sbc_conjugate_normal_and_miscalibration_detection(enable_x64) -> None:
    sigma_y = 0.7

    def prior_sample(key):
        return {"theta": jax.random.normal(key, (), dtype=jnp.float64)}

    def simulate(theta, key):
        return theta["theta"] + sigma_y * jax.random.normal(key, (), dtype=jnp.float64)

    def log_post(theta, y_obs):
        t = theta["theta"]
        return -0.5 * (t**2) - 0.5 * ((y_obs - t) / sigma_y) ** 2

    sampler = hp.prob.HMCSampler(
        log_post,
        step_size=0.3,
        n_leapfrog=5,
        target_accept=0.8,
        adapt_step_size=True,
        has_context=True,
    )

    def infer_calibrated(y_obs, key):
        res = sampler.sample(
            {"theta": jnp.asarray(0.0, dtype=jnp.float64)},
            rng_key=key,
            n_warmup=60,
            n_samples=39,
            n_chains=1,
            thin=2,
            init_jitter=0.05,
            context=y_obs,
        )
        return hp.prob.flatten_chains(res.samples)

    sbc_good = hp.prob.simulation_based_calibration(
        prior_sample,
        simulate,
        infer_calibrated,
        rng_key=jax.random.PRNGKey(21),
        n_replications=64,
        n_bins=10,
    )
    assert sbc_good.ranks.shape == (64, 1)
    assert sbc_good.n_posterior_draws == 39
    assert float(sbc_good.chi2_pvalue[0]) > 0.01
    assert abs(float(sbc_good.rank_mean_z[0])) < 3.0
    assert float(sbc_good.max_ecdf_diff[0]) < 0.25
    assert sbc_good.warnings == ()
    json.dumps(sbc_good.to_dict(), allow_nan=False)

    def infer_biased(y_obs, key):
        draws = infer_calibrated(y_obs, key)
        return {"theta": draws["theta"] + 2.0}

    sbc_bad = hp.prob.simulation_based_calibration(
        prior_sample,
        simulate,
        infer_biased,
        rng_key=jax.random.PRNGKey(21),
        n_replications=64,
        n_bins=10,
    )
    assert float(sbc_bad.chi2_pvalue[0]) < 1e-4
    assert abs(float(sbc_bad.rank_mean_z[0])) > 4.0
    assert sbc_bad.warnings


def test_phase_b3_lazy_jax_import_subprocess() -> None:
    code = """
import sys

class BlockJax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("Blocked eager jax import: " + fullname)

sys.meta_path.insert(0, BlockJax())
import hpfracc as hp

sampler = hp.prob.HMCSampler(lambda p: p)
assert callable(hp.prob.fit_vi)
assert callable(hp.prob.sample_hmc)
assert callable(hp.prob.posterior_predictive_samples)
assert callable(hp.prob.posterior_predictive_check)
assert callable(hp.prob.simulation_based_calibration)
assert callable(sampler.sample)
assert hp.prob.PPCResult(0.9, 0.9, 0.1, 0.1, 0.2).to_dict()["rmse"] == 0.1
assert "jax" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
