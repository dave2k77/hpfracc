# Cookbook 4: Controlled Volterra–Lévy FSDEs, Synaptic Filters & BlackJAX

> **Stability & Release Status:** The APIs in this cookbook landed on `main`
> as **unreleased v0.2.0 Milestone 1** (`Experimental` tier). They are not yet
> part of the tagged `0.1.0.post1` PyPI release. Always check
> [Roadmap](../developer/roadmap.md#post-v01-roadmap-v02-and-v03) and
> [Domain Model Guardrails](../developer/domain-model-guardrails.md).

This tutorial walks through HPFRACC's three-axis controlled Caputo–Lévy
Volterra FSDE engine:

1. deterministic smooth-basis schedules for relaxation $\lambda(t)$ and forcing
   $\sigma(t)$ (`hp.prob.SmoothBasisSchedule`),
2. symmetric $\alpha$-stable Lévy and Student-$t$ innovations with runtime
   $L^\alpha$-integrability enforcement
   (`hp.prob.validate_fractional_levy_admissibility`),
3. pairing the exact $O(N^2)$ full-history solver
   (`hp.prob.simulate_volterra_fsde`) with the $O(NK)$ SOE resolvent
   exponential-Euler solver (`hp.prob.fit_soe_resolvent`,
   `hp.prob.simulate_soe_resolvent_fsde`),
4. held-input two-stage synaptic observation filtering
   (`hp.observe.TwoStageSynapticFilter`, `hp.observe.AffineObservationMap`), and
5. optional lazy BlackJAX interoperability
   (`hp.prob.as_blackjax_logdensity`, `hp.prob.sample_blackjax_nuts`).

## 1. Smooth-Basis Schedules & Heavy-Tailed Innovations

HPFRACC separates fractional order (`order`, $\beta \in (0, 1]$) from tail
heaviness (`tail_index`, $\alpha \in (1, 2]$) and Student-$t$ degrees of
freedom (`df`). For $L^\alpha(0, T)$ kernel integrability, the solver enforces:

$$
\beta > 1 - \frac{1}{\alpha}.
$$

```python
import jax
import jax.numpy as jnp
import hpfracc as hp

ts = jnp.linspace(0.0, 2.0, 65, dtype=jnp.float32)

# Positive smooth schedules: exp(intercept + sum_k coeffs[k-1] B_k(u))
damping_schedule = hp.prob.SmoothBasisSchedule(
    intercept=0.2, coeffs=(0.15, -0.05), basis="cosine"
)
forcing_schedule = hp.prob.SmoothBasisSchedule(
    intercept=-1.8, coeffs=(0.25,), basis="legendre"
)

# Check admissibility before simulation (order=0.6 > 1 - 1/1.7 ≈ 0.412)
hp.prob.validate_fractional_levy_admissibility(order=0.6, tail_index=1.7)

# Sample symmetric alpha-stable Lévy variates directly (Chambers-Mallows-Stuck)
k_levy, k_stud = jax.random.split(jax.random.PRNGKey(7))
levy_draws = hp.prob.sample_symmetric_alpha_stable(
    k_levy, (16,), tail_index=1.7, scale=1.0, dtype=jnp.float32
)
student_draws = hp.prob.sample_student_t(
    k_stud, (16,), df=5.0, scale=1.0, normalize_variance=True, dtype=jnp.float32
)
print("damping[0]:", float(damping_schedule(ts)[0]), "levy shape:", levy_draws.shape)
```

## 2. Exact Volterra Reference vs. SOE Resolvent

For linear relaxation with constant damping $\lambda$, compare the exact
$O(N^2)$ Caputo–Lévy solver against a log-midpoint sum-of-exponentials (SOE)
resolvent audited directly in **both** $L^1(0, T)$ and $L^\alpha(0, T)$ norms:

```python
import jax
import jax.numpy as jnp
import hpfracc as hp

dt = 0.02
ts = jnp.arange(101, dtype=jnp.float32) * dt
order = 0.7
damping = 1.2
tail_index = 2.0

# 1. Exact O(N^2) reference trajectory driven by Gaussian innovations
innov_spec = hp.prob.InnovationSpec(family="gaussian", tail_index=2.0)
key = jax.random.PRNGKey(42)

ref_sol = hp.prob.simulate_volterra_fsde(
    ts=ts,
    dt=dt,
    order=order,
    initial_state=jnp.asarray(1.0, dtype=jnp.float32),
    damping=damping,
    forcing_scale=0.15,
    innovation=innov_spec,
    rng_key=key,
)

# 2. Fit & audit SOE resolvent in L^1(0, T) and L^alpha(0, T)
soe = hp.prob.fit_soe_resolvent(
    order=order,
    damping=damping,
    n_modes=24,
    q_min=1e-4,
    q_max=1e4,
)
audit = hp.prob.soe_resolvent_lalpha_error(
    soe, horizon=float(ts[-1]), tail_index=tail_index, dt=dt, n_quad=128
)
print(
    "L1 error:", audit.l1_error,
    "L^alpha rel error:", audit.relative_lalpha_error,
)

# 3. O(NK) SOE exponential-Euler simulation with the same PRNG key
fast_sol = hp.prob.simulate_soe_resolvent_fsde(
    ts=ts,
    dt=dt,
    resolvent=soe,
    initial_state=jnp.asarray(1.0, dtype=jnp.float32),
    forcing_scale=0.15,
    innovation=innov_spec,
    rng_key=key,
)
print("ref final:", float(ref_sol.latent_state[-1]), "soe final:", float(fast_sol.latent_state[-1]))
```

## 3. Two-Stage Synaptic Filter & Affine Observation Map

Apply the exact held-input discretisation of
$(1 + \tau_e \frac{d}{dt})^2 y = \text{gain} \cdot x$, then compose drift,
multiplicative gain, and optional Gaussian sensor noise:

```python
import jax
import hpfracc as hp

syn_filter = hp.observe.TwoStageSynapticFilter(tau_e=0.05, gain=1.0)
obs_map = hp.observe.AffineObservationMap(
    drift=0.05,
    gain=1.2,
    synaptic_filter=syn_filter,
)
obs_res = obs_map.observe(
    fast_sol,
    dt=dt,
    mode="probabilistic",
    noise_scale=0.01,
    rng_key=jax.random.PRNGKey(99),
)
print("signals shape:", obs_res.signals.shape, "mode:", obs_res.mode)
```

## 4. Optional BlackJAX Log-Density Adapter

Wrap any scalar JAX log-probability callable into a BlackJAX-compatible
`logdensity_fn`. Passing `tail_index < 2` raises `ValueError` unless you
explicitly opt in with `allow_infinite_variance=True`:

```python
import jax.numpy as jnp
import hpfracc as hp

def log_prob(params):
    return -0.5 * (params["rate"] + 1.0) ** 2 / 0.25

logdensity_fn = hp.prob.as_blackjax_logdensity(log_prob, tail_index=2.0)
print("logdensity(-1.0):", float(logdensity_fn({"rate": jnp.asarray(-1.0)})))

# When the optional `blackjax` package is installed:
# mcmc_res = hp.prob.sample_blackjax_nuts(
#     logdensity_fn,
#     {"rate": jnp.asarray(0.0)},
#     rng_key=jax.random.PRNGKey(0),
# )
```

For mathematical definitions, see
[Probabilistic & Volterra Workflows](../theory/probabilistic.md) and
[Brain & Observation Models](../theory/brain_models.md).
