import jax
import jax.numpy as jnp

import hpfracc as hp


def linear_compartment(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return params["rate"] * state


ts = jnp.linspace(0.0, 2.0, 41, dtype=jnp.float32)
solver = hp.solvers.PredictorCorrector(
    dt=float(ts[1] - ts[0]),
    order=jnp.asarray(0.75, dtype=ts.dtype),
    weight_evaluation="stable",
)
model = hp.nn.NeuralFODE(dynamics=linear_compartment, solver=solver)
y0 = jnp.asarray([1.0], dtype=jnp.float32)

true_params = {"rate": jnp.asarray(-0.9, dtype=jnp.float32)}
noise_scale = 0.03
k_obs, k_vi, k_hmc, k_ppc = jax.random.split(jax.random.PRNGKey(17), 4)
clean = model(ts=ts, initial_state=y0, params=true_params).latent_state
obs = clean + noise_scale * jax.random.normal(
    k_obs, clean.shape, dtype=jnp.float32
)


def mse_obj(params):
    pred = model(ts=ts, initial_state=y0, params=params).latent_state
    return hp.nn.mse_loss(pred, obs)


fit_res = hp.train.Trainer(mse_obj, hp.train.adam(0.05)).fit(
    {"rate": jnp.asarray(-0.3, dtype=jnp.float32)}, n_steps=100
)


def log_post(params):
    prior = -0.5 * (params["rate"] / 2.0) ** 2
    pred = model(ts=ts, initial_state=y0, params=params).latent_state
    ll = hp.prob.gaussian_log_likelihood(pred, obs, noise_scale=noise_scale)
    return prior + ll


vi_res = hp.prob.fit_vi(
    log_post,
    fit_res.best_params,
    rng_key=k_vi,
    n_steps=200,
    n_mc_samples=16,
    n_posterior_samples=256,
    init_log_scale=-2.5,
)
hmc_res = hp.prob.sample_hmc(
    log_post,
    vi_res.loc,
    rng_key=k_hmc,
    n_samples=200,
    n_warmup=100,
    n_chains=2,
    step_size=0.015,
    n_leapfrog=4,
)
flat = hp.prob.flatten_chains(hmc_res.samples)
ppc_pred = hp.prob.posterior_predictive_samples(
    model,
    ts=ts,
    initial_state=y0,
    param_samples=flat,
    interval_mass=0.9,
    observation_noise_scale=noise_scale,
    rng_key=k_ppc,
)
ppc = hp.prob.posterior_predictive_check(ppc_pred, obs, nominal_coverage=0.9)
print(
    f"HMC mean={float(jnp.mean(flat['rate'])):.4f}, "
    f"rhat={float(hmc_res.rhat['rate']):.4f}, "
    f"ess={float(hmc_res.ess['rate']):.1f}, "
    f"ppc_cov={ppc.empirical_coverage:.3f}"
)
hp.viz.plot_posterior(
    flat["rate"],
    reference_value=float(true_params["rate"]),
    title="Posterior for Decay Rate Parameter",
    xlabel="rate",
).save("/tmp/hpfracc_ch6_posterior.svg")
