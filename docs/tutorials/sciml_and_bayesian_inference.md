# Cookbook 2: SciML Models and JAX-Native Bayesian Inference

This cookbook walks through parameter recovery with `hp.nn` + `hp.train` and
full uncertainty quantification (VI initialization -> HMC -> PPC -> SBC) using
`hp.prob`.

## 1. Differentiable NeuralFODE + Trainer Parameter Recovery

```python
import jax.numpy as jnp
import hpfracc as hp

def linear_rhs(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return params["rate"] * state

ts = jnp.linspace(0.0, 1.0, 21, dtype=jnp.float32)
solver = hp.solvers.PredictorCorrector(
    dt=float(ts[1] - ts[0]), order=jnp.asarray(0.75, dtype=jnp.float32)
)
model = hp.nn.NeuralFODE(dynamics=linear_rhs, solver=solver)
y0 = jnp.asarray([1.0], dtype=jnp.float32)
target = model(
    ts=ts, initial_state=y0, params={"rate": jnp.asarray(-0.8, dtype=jnp.float32)}
).latent_state

def loss_fn(params):
    pred = model(ts=ts, initial_state=y0, params=params).latent_state
    return hp.nn.mse_loss(pred, target)

trainer = hp.train.Trainer(loss_fn, hp.train.adam(0.05))
fit_res = trainer.fit({"rate": jnp.asarray(-0.4, dtype=jnp.float32)}, n_steps=120)
print("recovered rate:", float(fit_res.best_params["rate"]))
```

For PINN collocation without stepping an ODE solver, compute residual losses
directly via `hp.nn.caputo_pinn_loss` or `hp.nn.ansatz_pinn_loss`. For
inter-node coupling over graphs, wrap adjacency matrices with
`hp.nn.GraphCoupledDynamics`.

## 2. VI Warm-Start + HMC Calibration + PPC

Warm-starting HMC at mean-field VI location (`vi_res.loc`) prevents poor
initialization without changing the target log-posterior:

```python
import jax
import jax.numpy as jnp
import hpfracc as hp

# Reuse `model`, `ts`, `y0`, `target` from Section 1
noise_scale = 0.03
key_obs, key_vi, key_hmc, key_ppc = jax.random.split(jax.random.PRNGKey(0), 4)
obs = target + noise_scale * jax.random.normal(key_obs, target.shape, dtype=jnp.float32)

def log_post(params):
    prior = -0.5 * (params["rate"] / 2.0) ** 2
    pred = model(ts=ts, initial_state=y0, params=params).latent_state
    return prior + hp.prob.gaussian_log_likelihood(pred, obs, noise_scale=noise_scale)

vi_res = hp.prob.fit_vi(
    log_post,
    {"rate": jnp.asarray(-0.5, dtype=jnp.float32)},
    rng_key=key_vi,
    n_steps=250,
    n_mc_samples=16,
    n_posterior_samples=256,
    init_log_scale=-2.5,
)
hmc_res = hp.prob.sample_hmc(
    log_post,
    vi_res.loc,
    rng_key=key_hmc,
    n_samples=200,
    n_warmup=100,
    n_chains=2,
    step_size=0.008,
    n_leapfrog=3,
)
flat = hp.prob.flatten_chains(hmc_res.samples)
ppc_pred = hp.prob.posterior_predictive_samples(
    model,
    ts=ts,
    initial_state=y0,
    param_samples=flat,
    interval_mass=0.9,
    observation_noise_scale=noise_scale,
    rng_key=key_ppc,
)
ppc = hp.prob.posterior_predictive_check(ppc_pred, obs, nominal_coverage=0.9)
print("rhat:", hmc_res.rhat, "ess:", hmc_res.ess, "coverage:", ppc.empirical_coverage)
```

For Bayesian workflow validation, run the inference benchmark suite or the
reproducible experiment config:

```bash
uv run --frozen python -m benchmarks.inference.suite --check
uv run --frozen python -B -m hpfracc.cli run-experiment experiments/configs/fode_vi_hmc_mvp.json --output-dir /tmp/vi_hmc_demo
```

See [Probabilistic Workflows](../theory/probabilistic.md) and
[Models Theory](../theory/models.md) for mathematical definitions and priors.
