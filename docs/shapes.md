# Shape, Batching, and Dtype Conventions

Consistent array axes and explicit precision rules make operators, solvers,
differentiable models, and probabilistic workflows composable across JAX
transformations (`jax.jit`, `jax.grad`, `jax.vmap`). This page summarizes
Engineering Contract §8 and the runtime rules verified by unit tests.

## Canonical Array Shapes

| Object | Shape | Notes |
| --- | --- | --- |
| Single state | `(..., state_dim)` or `()` | Stepwise dynamics operate on a single time-slice |
| Operator input / output | `(time, ...)` | Time is always axis `0` |
| Simulated trajectory (`latent_state`) | `(time, ...)` | Scalar `y0` gives `(time,)`; array `y0` preserves trailing shape |
| Observed signal (`ObservationResult.signals`) | `(time, ..., obs_dim)` | Returned by `hp.observe.run`, `AffineObservationMap.observe`, and `PhantomBrain.simulate` |
| Connectivity matrix (`W`) | `(n_nodes, n_nodes)` | Row-target, column-source: $(W E)_i = \sum_j W_{ij} E_j$ |
| Neural-mass node state | `(..., n_nodes, node_state_dim)` | For `FractionalWilsonCowan`, trailing axis is `(E, I)` (`node_state_dim = 2`) |
| Stochastic ensemble | `(time, n_trajectories, ...)` | `ensemble_axis = 1` in `diagnostics` |
| Adaptive solver output | `(max_steps + 2, ...)` | Padded with the final accepted state; slice or mask with `valid_mask` |
| MCMC chains (`MCMCResult.samples`) | `(n_chains, n_samples, ...)` per leaf | Use `hp.prob.flatten_chains` to merge leading chain/sample axes |
| Posterior predictive samples | `(n_draws, time, ...)` | Returned by `hp.prob.posterior_predictive_samples` |

Time is introduced as the **leading axis only after simulation**. Dynamics
callables receive a single state slice and follow the fixed keyword signature:

```python
def f(t, state, params, *, rng_key=None, inputs=None):
    ...
```

## Per-State Fractional Order Broadcasting

Uniform-grid operators (`hp.ops.caputo`, `hp.ops.riemann_liouville`,
`hp.ops.grunwald_letnikov`) accept either:

- a **scalar** order $\alpha \in (0, 1)$, or
- a **per-state** array broadcastable to the trailing state shape `x.shape[1:]`
  (never to the time axis `0`).

Supported combinations:

- `full`, `fft`, and `short_memory` on uniform grids support scalar or per-state
  orders for real and complex signals.
- `soe` history and nonuniform `t=` Caputo L1 accept **scalar orders only**.
- All deterministic Caputo solvers (`PredictorCorrector`,
  `ImplicitPredictorCorrector`, `NonUniformPredictorCorrector`,
  `AdaptivePredictorCorrector`, `AdaptiveForcingQuadrature`) accept **scalar
  orders only**.

See the [Capability & Evidence Matrix](validation/capabilities.md) for the exact
tested combinations.

## Adaptive Output Padding & `valid_mask`

`hp.solvers.AdaptivePredictorCorrector` and
`hp.solvers.AdaptiveForcingQuadrature` run fixed-shape masked `jax.lax.scan`
loops so they remain `jax.jit`-traceable. The returned arrays always have
length `max_steps + 2`:

- `diagnostics["n_nodes"]` equals `1 + n_accepted`.
- `diagnostics["valid_mask"]` is a boolean array of length `max_steps + 2` that
  is `True` on the initial node plus accepted steps and `False` on padded tail
  entries.
- Inside `jax.jit`, aggregate with `jnp.where(valid_mask, ..., 0.0)` instead of
  dynamic slicing `latent_state[:n_nodes]`.

## Working Precision (`float32` vs. `JAX_ENABLE_X64=1`)

HPFRACC respects explicit input dtypes and records `jax_enable_x64` in
`hp.config.Provenance`:

- **Preserve `float32` explicitly even when x64 is enabled** by passing
  `ts`, `initial_state`, `params`, and `order` as `float32` arrays (e.g.
  `order=jnp.asarray(0.7, dtype=ts.dtype)`). Passing a bare Python `float` when
  `JAX_ENABLE_X64=1` can promote array arithmetic to `float64` via JAX's
  default promotion rules.
- **High-precision refinement and audits** should enable x64 explicitly via
  `JAX_ENABLE_X64=1` (or `jax.config.update("jax_enable_x64", True)` before
  creating arrays) and inspect the returned array `.dtype` directly.
- **Experimental modules** (`hp.nn`, `hp.train`, `hp.prob`, `hp.brain`,
  `hp.observe`, `hp.metrics`, `hp.data`) include unit tests verifying `float32`
  preservation under `JAX_ENABLE_X64=1` for typed inputs.
- **Matrix contractions** use `precision="highest"` so NVIDIA Ampere/Blackwell
  GPUs do not silently downgrade `float32` contractions to TF32.
