# Differentiable Models

HPFRACC v0.1 keeps the first model layer deliberately small. Trainable models
use explicit JAX pytrees for parameters and regular Python callables for
dynamics.

## Neural FODE Wrapper

`hp.nn.NeuralFODE` wraps a dynamics function and a fixed-step solver:

```python
model = hp.nn.NeuralFODE(dynamics=f, solver=solver)
result = model(
    ts=ts,
    initial_state=y0,
    params=params,
)
```

The dynamics callable follows the same convention as the solver:

```python
f(t, state, params, *, rng_key=None, inputs=None)
```

Parameters are explicit pytrees. This keeps gradients visible and avoids
committing v0.1 to a neural-network framework before the numerical core APIs
stabilize.

## Losses and Updates

`hp.nn.trajectory_mse` computes mean-squared error between a model trajectory
and a target trajectory. `hp.nn.sgd_step` applies a simple pytree SGD update for
small examples and validation tests.

## Neural FSDE Wrapper

`hp.nn.NeuralFSDE` wraps an additive-noise Caputo fractional SDE solver
(`PredictorCorrector` with `order > 0.5` and `weight_evaluation="direct"`):

- Single stochastic calls delegate to `hp.prob.simulate_stochastic`.
- Batched `.ensemble(..., n_trajectories=...)` calls delegate to
  `hp.prob.simulate_stochastic_ensemble` with `(time, n_trajectories, ...)`
  leading axes.
- As in the underlying solver, shared per-interval Gaussian increments incur an
  `O(h^(2*alpha - 1))` drift-coupled variance bias recorded in solver
  warnings.

## Physics-Informed Caputo Residuals

`hp.nn.caputo_residual`, `hp.nn.caputo_pinn_loss`, and `hp.nn.ansatz_pinn_loss`
compute $D_C^\alpha y(t) - f(t, y(t), \theta)$ along discrete grids using
`hp.ops.caputo` (supporting uniform grids across `full`/`fft`/`short_memory`/
`soe` and non-uniform grids `t=ts` under `history="full"` with scalar `order`).
Because the Caputo L1 operator evaluates to zero at the initial node `t_0`, the
residual drops index `0` by default (`exclude_initial=True`) so non-zero right-
hand sides at `t_0` do not bias the interior residual. Composite PINN losses
combine residual MSE with optional initial-condition and sparse observation
MSE terms.

## Graph-Coupled Dynamics

`hp.nn.GraphCoupledDynamics` implements `f_local(t, y, params) + strength * C(y)`
for an `(n_nodes, n_nodes)` connectivity matrix `W` (either static or trainable
via `params`):

- `mode="raw"`: $W h$
- `mode="diffusive"`: $(W - D) h$, where $D = \operatorname{diag}(\sum_j W_{ij})$ (attractive when strength $> 0$)
- `mode="normalized_laplacian"`: $(D^{-1/2} W D^{-1/2} - I) h$ with isolated
  zero-degree nodes masked cleanly to zero.

All matrix products use `precision="highest"` and preserve `float32` operands.

## Experimental Training Loop (`hp.train`)

`hp.train.Trainer` provides a JIT-compiled pytree training loop backed by
pure-JAX `hp.train.sgd` / `hp.train.adam` (or any Optax-compatible
`(init, update)` transformation passed to `hp.train.as_optimizer`), scalar
loss/gradient-norm tracking, automatic finite-parameter restoration on NaN/Inf,
early stopping, and pickle-free `.npz` + JSON checkpoint serialization
(`hp.train.save_checkpoint` / `hp.train.load_checkpoint`).

## Current Limitations

- No Equinox or Optax runtime dependency is required; Optax transforms work via
  optional `(init, update)` duck-typing.
- All `hp.nn` and `hp.train` interfaces remain experimental.
- General nonlinear/multiplicative FSDE convergence, physics-informed residual
  accuracy on non-smooth solutions near `t_0` under uniform L1, and SVI/MCMC
  inference remain active Phase B work.
