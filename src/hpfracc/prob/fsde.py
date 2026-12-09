"""Experimental stochastic fractional differential equation helpers."""

from __future__ import annotations

from numbers import Integral

from hpfracc._backend import get_jax, get_jnp, is_tracer_conversion_error
from hpfracc.ops._special import _rgamma1p
from hpfracc.solvers import PredictorCorrector, SimulationResult, SolverInfo
from hpfracc.solvers._uniform import _history_dot, _pece_weights
from hpfracc.solvers._validation import (
    _inputs_at,
    _validate_scalar_order,
    _validate_time_grid,
)
from hpfracc.typing import DynamicsFn, PRNGKey, PyTree

_FSDE_CTX = "hpfracc.prob stochastic simulations"


def simulate_stochastic(
    *,
    model: DynamicsFn,
    diffusion: DynamicsFn,
    ts: PyTree,
    solver: PredictorCorrector,
    initial_state: PyTree,
    params: PyTree,
    rng_key: PRNGKey,
    inputs: PyTree | None = None,
) -> SimulationResult:
    """Simulate an additive-noise Caputo FSDE with a fractional Euler-Maruyama step.

    Solves ``D_C^alpha y(t) = f(t, y) + g(t, y) xi(t)`` for ``1/2 < alpha < 1``,
    where ``xi`` is Gaussian white noise. In integral form the stochastic term is
    the Riemann-Liouville fractional integral of the noise,

    ``(1 / Gamma(alpha)) * integral_0^t (t - s)^(alpha - 1) g(s, y) dW(s)``,

    discretised with the exact per-interval kernel variance

    ``w_{j,n} = integral_{t_j}^{t_{j+1}} (t_n - s)^(2 alpha - 2) ds``

    using one shared standard normal draw ``xi_j`` per interval ``j`` across all
    future steps ``t_n > t_j`` alongside the Diethelm predictor-corrector drift.
    For ``f = 0`` (pure additive noise), this reproduces the exact marginal
    variance; for nonzero drift ``f``, the rank-1 shared ``xi_j`` across future
    steps introduces an ``O(h^(2 alpha - 1))`` discrete-vs-continuous variance
    discrepancy that vanishes under grid refinement.

    Restricted to :class:`~hpfracc.solvers.PredictorCorrector` with
    ``weight_evaluation="direct"`` and ``alpha > 0.5`` (since white-noise
    fractional integrals are singular for ``alpha <= 0.5``).
    """

    if not isinstance(solver, PredictorCorrector):
        msg = (
            "simulate_stochastic requires a PredictorCorrector solver; "
            f"got {type(solver).__name__}."
        )
        raise TypeError(msg)
    if getattr(solver, "weight_evaluation", "direct") != "direct":
        raise NotImplementedError(
            "Stable weight evaluation is currently supported by deterministic "
            "solvers only; stochastic drift/noise weights require separate validation."
        )

    jax = get_jax(_FSDE_CTX)
    jnp = get_jnp(_FSDE_CTX)
    times = jnp.asarray(ts)
    _validate_time_grid(times, solver.dt)

    y0_raw = jnp.asarray(initial_state)
    alpha = _validate_scalar_order(solver.order)
    try:
        alpha_concrete = float(alpha)
    except (TypeError, ValueError) as exc:
        if not is_tracer_conversion_error(exc):
            raise
    else:
        if not alpha_concrete > 0.5:
            msg = (
                "Additive-noise Caputo FSDE requires order > 0.5: the stochastic "
                "fractional integral of white noise is singular for order <= 0.5. "
                f"Got order={solver.order}."
            )
            raise ValueError(msg)

    n_time = int(times.shape[0])
    inputs_0 = _inputs_at(inputs, 0, n_time)
    f0_raw = jnp.asarray(model(times[0], y0_raw, params, rng_key=None, inputs=inputs_0))
    g0_raw = jnp.asarray(
        diffusion(times[0], y0_raw, params, rng_key=None, inputs=inputs_0)
    )
    state_dtype = jnp.result_type(
        y0_raw.dtype, f0_raw.dtype, g0_raw.dtype, alpha, float
    )
    real_dtype = jnp.zeros((), dtype=state_dtype).real.dtype

    y0 = jnp.asarray(y0_raw, dtype=state_dtype)
    f0 = jnp.asarray(f0_raw, dtype=state_dtype)
    g0 = jnp.asarray(g0_raw, dtype=state_dtype)
    alpha_t = jnp.asarray(alpha, dtype=real_dtype)
    h_t = jnp.asarray(float(solver.dt), dtype=real_dtype)

    predictor_scale = (h_t**alpha_t) * _rgamma1p(alpha_t)
    corrector_scale = predictor_scale / (alpha_t + 1.0)
    inv_gamma_alpha = alpha_t * _rgamma1p(alpha_t)
    two_alpha_minus_one = (
        jnp.asarray(2.0, dtype=real_dtype) * alpha_t
        - jnp.asarray(1.0, dtype=real_dtype)
    )

    indices = jnp.arange(n_time)
    increments = jax.random.normal(rng_key, (n_time, *y0.shape), dtype=real_dtype)
    drift_history0 = jnp.zeros((n_time, *y0.shape), dtype=state_dtype).at[0].set(f0)
    diffusion_history0 = (
        jnp.zeros((n_time, *y0.shape), dtype=state_dtype).at[0].set(g0)
    )

    def step_fn(carry: PyTree, step: PyTree) -> tuple[PyTree, PyTree]:
        drift_history, diffusion_history = carry
        valid = indices < step
        lag = jnp.where(valid, (step - indices).astype(real_dtype), 1.0)

        predictor_weights, corrector_weights = _pece_weights(
            step, indices, alpha_t, state_dtype
        )
        predicted = y0 + predictor_scale * _history_dot(
            predictor_weights, drift_history
        )
        predicted_f = model(
            times[step],
            predicted,
            params,
            rng_key=None,
            inputs=_inputs_at(inputs, step, n_time),
        )
        drift = y0 + corrector_scale * (
            _history_dot(corrector_weights, drift_history) + predicted_f
        )

        # Evaluate lag**p - (lag - 1)**p without subtractive cancellation for lag > 1.
        lag_gt1 = lag > 1.0
        safe_lag = jnp.where(lag_gt1, lag, 2.0)
        p = two_alpha_minus_one
        kernel_diff = jnp.where(
            lag_gt1,
            -(safe_lag**p) * jnp.expm1(p * jnp.log1p(-1.0 / safe_lag)),
            jnp.asarray(1.0, dtype=real_dtype),
        )
        interval_variance = (h_t**p) * kernel_diff / p
        increment_weights = jnp.where(
            valid,
            jnp.sqrt(
                jnp.maximum(interval_variance, jnp.asarray(0.0, dtype=real_dtype))
            ),
            jnp.asarray(0.0, dtype=real_dtype),
        )
        stochastic = inv_gamma_alpha * _history_dot(
            increment_weights, diffusion_history * increments
        )
        corrected = drift + stochastic

        step_inputs = _inputs_at(inputs, step, n_time)
        next_f = jnp.asarray(
            model(times[step], corrected, params, rng_key=None, inputs=step_inputs),
            dtype=state_dtype,
        )
        next_g = jnp.asarray(
            diffusion(
                times[step], corrected, params, rng_key=None, inputs=step_inputs
            ),
            dtype=state_dtype,
        )
        carry = (
            drift_history.at[step].set(next_f),
            diffusion_history.at[step].set(next_g),
        )
        return carry, corrected

    _, tail = jax.lax.scan(
        step_fn, (drift_history0, diffusion_history0), jnp.arange(1, n_time)
    )
    values = jnp.concatenate([y0[jnp.newaxis, ...], tail], axis=0)

    info = SolverInfo(
        name="stochastic_predictor_corrector",
        method="caputo_fractional_euler_maruyama",
        fractional_order=alpha,
        step_size=float(solver.dt),
        n_steps=int(n_time - 1),
        diagnostics={
            "history": "full",
            "grid": "uniform",
            "noise": "additive",
            "weight_evaluation": "direct",
        },
        warnings=(
            "Experimental additive-noise FSDE for order > 0.5 using shared "
            "per-interval normal increments (O(h^(2*alpha-1)) drift-coupled "
            "variance bias); validated against the analytic linear-FSDE "
            "variance but not a general stochastic numerics guarantee.",
        ),
    )
    return SimulationResult(ts=times, latent_state=values, solver_info=info)


def simulate_stochastic_ensemble(
    *,
    model: DynamicsFn,
    diffusion: DynamicsFn,
    ts: PyTree,
    solver: PredictorCorrector,
    initial_state: PyTree,
    params: PyTree,
    rng_key: PRNGKey,
    n_trajectories: int,
    inputs: PyTree | None = None,
) -> SimulationResult:
    """Simulate a batched ensemble of independent additive-noise Caputo FSDEs.

    Vectorizes :func:`simulate_stochastic` across ``n_trajectories`` split PRNG
    keys via ``jax.vmap``, returning ``latent_state`` with leading time axis
    ``(time, n_trajectories, *initial_state.shape)``.
    """

    if (
        isinstance(n_trajectories, bool)
        or not isinstance(n_trajectories, Integral)
        or int(n_trajectories) < 1
    ):
        msg = (
            f"Expected positive integer n_trajectories, got {n_trajectories!r}."
        )
        raise ValueError(msg)
    if not isinstance(solver, PredictorCorrector):
        msg = (
            "simulate_stochastic_ensemble currently supports only PredictorCorrector "
            f"(uniform grid, direct weights); got {type(solver).__name__}."
        )
        raise TypeError(msg)

    n_traj = int(n_trajectories)
    jax, jnp = get_jax(_FSDE_CTX), get_jnp(_FSDE_CTX)
    times = jnp.asarray(ts)
    _validate_time_grid(times, solver.dt)
    alpha = _validate_scalar_order(solver.order)
    keys = jax.random.split(rng_key, n_traj)

    def run_member(key: PRNGKey) -> PyTree:
        return simulate_stochastic(
            model=model,
            diffusion=diffusion,
            ts=times,
            solver=solver,
            initial_state=initial_state,
            params=params,
            rng_key=key,
            inputs=inputs,
        ).latent_state

    trajectories = jax.vmap(run_member, out_axes=1)(keys)
    info = SolverInfo(
        name="stochastic_predictor_corrector_ensemble",
        method="caputo_fractional_euler_maruyama",
        fractional_order=alpha,
        step_size=float(solver.dt),
        n_steps=int(times.shape[0] - 1),
        diagnostics={
            "history": "full",
            "grid": "uniform",
            "noise": "additive",
            "weight_evaluation": "direct",
            "n_trajectories": n_traj,
            "ensemble_axis": 1,
        },
        warnings=(
            "Experimental additive-noise FSDE ensemble for order > 0.5 using "
            "shared per-interval normal increments (O(h^(2*alpha-1)) "
            "drift-coupled variance bias); validated against the analytic "
            "linear-FSDE variance but not a general stochastic numerics "
            "guarantee.",
        ),
    )
    return SimulationResult(ts=times, latent_state=trajectories, solver_info=info)
