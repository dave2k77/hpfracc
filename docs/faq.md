# Frequently Asked Questions

## Installation & Precision

### Does installing `hpfracc` pull in SciPy, Matplotlib, or BlackJAX?

No. The core package depends only on `jax>=0.4.30`. Validation tools (`scipy`,
`mpmath`, `hypothesis`, `pytest`) live in the `test` extra, documentation tools
in `docs`, and integrations such as `blackjax`, `optax`, and `matplotlib` are
optional runtime extras loaded lazily only when used.

### How do I run on an NVIDIA GPU without breaking my CPU environment?

Install the Linux x86-64 extra `pip install "hpfracc[cuda13]"`, or in a source
checkout point `UV_PROJECT_ENVIRONMENT` at a separate venv (see
[Installation](installation.md#source-checkout-uv-locked-environment)). Always
pass `JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false` when checking
devices with `hpfracc info`.

### Why did my `float32` array promote to `float64` when `JAX_ENABLE_X64=1`?

Passing a bare Python `float` literal (such as `order=0.7`) into JAX arithmetic
while `x64` is enabled can promote outputs to `float64`. To preserve `float32`
end-to-end, pass typed JAX scalars:

```python
order = jnp.asarray(0.7, dtype=jnp.float32)
```

## Operators & Solvers

### Why does `hp.ops.caputo` return raw arrays instead of metadata?

Operators default to `return_info=False` for lightweight numerical composition
and autodiff. Pass `return_info=True` to receive an `OperatorResult` carrying
`values` and `operator_info` (with `.to_dict()` JSON export).

### Why does returning `SimulationResult` from `@jax.jit` fail?

`SimulationResult`, `OperatorResult`, and `SolverInfo` are frozen dataclasses,
not registered JAX pytrees. Inside `@jax.jit`, return array fields and numeric
diagnostics (`result.latent_state`, `result.solver_info.diagnostics["success"]`,
`valid_mask`, etc.) instead of the container itself.

### Why are adaptive solver trajectories longer than `n_accepted + 1`?

`AdaptivePredictorCorrector` and `AdaptiveForcingQuadrature` execute a
fixed-length masked `jax.lax.scan` so they stay JIT-traceable. Output arrays
always have length `max_steps + 2`, padded by repeating the last accepted entry.
Inspect `diagnostics["success"]`, `diagnostics["n_nodes"]`, and
`diagnostics["valid_mask"]` before computing summary statistics.

### Why did `ImplicitPredictorCorrector` report `newton_converged=True` yet produce a negative state?

The implicit residual check verifies only the algebraic corrector equation
$y_n = C + s f(t_n, y_n)$, not positivity or continuous-time accuracy. On
coarse grids, linear decay $f = -k y$ produces a first step
$(1 - \alpha \mu)/(1 + \mu)$ with $\mu = k \Delta t^\alpha / \Gamma(\alpha + 2)$,
which can turn negative despite converged Newton iterations. Refine `dt` and
consider `weight_evaluation="stable"`. See
[Nonlinear Implicit Audit](validation/implicit-nonlinear.md).

### Why does `soe_tol` raise `ValueError` under `jax.grad` or with `soe_fit="legacy"`?

Automatic pole selection (`soe_tol` / `soe_pole_candidates`) requires
`history="soe"`, `soe_fit="scaled_tail"`, uniform grids, and a concrete scalar
`order`. If no candidate meets `soe_tol`, HPFRACC raises `ValueError` rather
than silently falling back to full history.

## Stochastic, Volterra & Probabilistic Workflows

### Why does `hp.prob.simulate_stochastic` raise `ValueError` for `order <= 0.5`?

For white-noise additive Caputo FSDEs ($\text{tail\_index} = 2$), the kernel
$(t - s)^{\alpha - 1}$ is square-integrable in $L^2(0, T)$ only when
$\alpha > 1/2$. At or below $1/2$, the stochastic variance integral diverges.

### What is the Caputo–Lévy admissibility condition?

For symmetric $\alpha$-stable Lévy innovations with tail index
$\alpha \in (1, 2]$ and fractional derivative order $\beta \in (0, 1]$, local
$L^\alpha(0, T)$ integrability of the resolvent kernel requires:

$$
\beta > 1 - \frac{1}{\alpha}.
$$

`hp.prob.validate_fractional_levy_admissibility` enforces this at runtime
(reducing to $\beta > 0.5$ when $\alpha = 2$). Note HPFRACC uses unambiguous
keyword names `order` ($\beta$), `tail_index` ($\alpha$), and `df` (Student-$t$
degrees of freedom).

### `sample_blackjax_nuts` raises `ImportError` — why?

`blackjax` is an optional integration. Install it separately
(`pip install blackjax`), or use the pure-JAX built-in samplers
`hp.prob.sample_hmc` and `hp.prob.fit_vi` which require no extra dependencies.

## Scope & Validation

### Can HPFRACC outputs be used for clinical diagnosis or EEG interpretation?

No. HPFRACC is research software only. Brain, connectome, observation,
criticality, and synthetic EEG modules are experimental, strictly model- and
measurement-relative prototypes under
[Domain Model Guardrails](developer/domain-model-guardrails.md).
