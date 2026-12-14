import jax
import jax.numpy as jnp

import hpfracc as hp

ts = jnp.linspace(0.0, 1.0, 41, dtype=jnp.float32)
alpha_pinn = jnp.asarray(0.7, dtype=jnp.float32)
gamma_1m_a = float(jnp.exp(jax.lax.lgamma(jnp.asarray(1.3, dtype=jnp.float32))))


def linear_ansatz(t, params):
    return (params["c0"] + params["c1"] * t)[:, None]


obs_idx = jnp.asarray([0, 20, 40], dtype=jnp.int32)
obs_vals = (1.0 - 0.3 * ts[obs_idx])[:, None]


def pinn_obj(params):
    def forced_dyn(t, y, p, *, rng_key=None, inputs=None):
        del p, rng_key, inputs
        exact_cap = (t ** 0.3) / gamma_1m_a
        exact_y = 1.0 - 0.3 * t
        return -0.5 * y + (-0.3 * exact_cap + 0.5 * exact_y)

    return hp.nn.ansatz_pinn_loss(
        linear_ansatz,
        ts,
        forced_dyn,
        params,
        order=alpha_pinn,
        initial_condition=jnp.asarray([1.0], dtype=jnp.float32),
        observations=obs_vals,
        obs_indices=obs_idx,
        ic_weight=10.0,
        obs_weight=10.0,
        residual_weight=1.0,
        history="fft",
    )


pinn_fit = hp.train.Trainer(pinn_obj, hp.train.adam(0.05)).fit(
    {
        "c0": jnp.asarray(0.5, dtype=jnp.float32),
        "c1": jnp.asarray(0.0, dtype=jnp.float32),
    },
    n_steps=150,
)
print(
    f"PINN c0={float(pinn_fit.best_params['c0']):.4f} (1.0), "
    f"c1={float(pinn_fit.best_params['c1']):.4f} (-0.3)"
)

k_obs, k_hmc = jax.random.split(jax.random.PRNGKey(99), 2)
ts_obs = jnp.linspace(0.0, 2.0, 41, dtype=jnp.float32)
dt_obs = float(ts_obs[1] - ts_obs[0])
y0 = jnp.asarray([1.0], dtype=jnp.float32)


def decay_rhs(t, s, p, *, rng_key=None, inputs=None):
    del t, p, rng_key, inputs
    return -1.0 * s


y_true = hp.solvers.simulate(
    model=decay_rhs,
    ts=ts_obs,
    solver=hp.solvers.PredictorCorrector(
        dt=dt_obs, order=jnp.asarray(0.70, dtype=jnp.float32)
    ),
    initial_state=y0,
    params={},
).latent_state
noisy_y = y_true + 0.02 * jax.random.normal(
    k_obs, y_true.shape, dtype=jnp.float32
)


def log_post_eta(params):
    eta = params["order_logit"]
    alpha_val = jax.nn.sigmoid(eta)
    solver = hp.solvers.PredictorCorrector(
        dt=dt_obs, order=alpha_val, weight_evaluation="direct"
    )
    pred = hp.solvers.simulate(
        model=decay_rhs,
        ts=ts_obs,
        solver=solver,
        initial_state=y0,
        params={},
    ).latent_state
    log_jac = jax.nn.log_sigmoid(eta) + jax.nn.log_sigmoid(-eta)
    log_prior = -0.5 * (eta / 1.5) ** 2 + log_jac
    return log_prior + hp.prob.gaussian_log_likelihood(
        pred, noisy_y, noise_scale=0.02
    )


hmc_alpha = hp.prob.sample_hmc(
    log_post_eta,
    {"order_logit": jnp.asarray(0.5, dtype=jnp.float32)},
    rng_key=k_hmc,
    n_samples=150,
    n_warmup=80,
    n_chains=2,
    step_size=0.04,
    n_leapfrog=4,
)
draws = jax.nn.sigmoid(hp.prob.flatten_chains(hmc_alpha.samples)["order_logit"])
print(
    f"Inferred alpha={float(jnp.mean(draws)):.4f} (true 0.7000) | "
    f"rhat={float(hmc_alpha.rhat['order_logit']):.4f} | "
    f"ess={float(hmc_alpha.ess['order_logit']):.1f}"
)
