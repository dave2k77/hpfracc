"""Uniform-grid explicit and implicit Caputo predictor-corrector solvers."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_real_numeric_dtype
from hpfracc.ops._special import _rgamma1p
from hpfracc.solvers._validation import (
    _diagnostic_value,
    _inputs_at,
    _maybe_concrete_int,
    _validate_dt,
    _validate_scalar_order,
    _validate_time_grid,
)
from hpfracc.solvers._weights import _stable_pece_weights, _validate_weight_evaluation
from hpfracc.solvers.base import SimulationResult, SolverInfo
from hpfracc.typing import DynamicsFn, PyTree

_SOLVER_CTX = "hpfracc.solvers numerical solvers"


@dataclass(frozen=True, slots=True)
class PredictorCorrector:
    """Configuration for the full-history Caputo PECE solver.

    The implementation targets scalar Caputo initial value problems with
    ``0 < order < 1`` on a positive, uniform timestep grid.

    ``weight_evaluation="stable"`` evaluates the same full-history weights
    through interval moments. The default ``"direct"`` evaluates their closed
    forms with cancellation-safe power differences and positive binomial
    series. Neither choice changes the discretization order or stability region;
    direct evaluation no longer preserves the original floating-point roundoff.
    """

    dt: float
    order: float
    weight_evaluation: str = "direct"

    def __post_init__(self) -> None:
        _validate_dt(self.dt)
        _validate_weight_evaluation(self.weight_evaluation)
        # _validate_scalar_order uses as_order (not validate_order) so a
        # PredictorCorrector can be built with a traced scalar order inside
        # jax.grad/jax.jit; concrete orders are validated against (0, 1).
        _validate_scalar_order(self.order)


@dataclass(frozen=True, slots=True)
class ImplicitPredictorCorrector:
    """Configuration for the full-history **implicit** Caputo solver.

    Unlike :class:`PredictorCorrector` (explicit PECE, one corrector pass), this
    solves the fractional Adams-Moulton corrector equation
    ``y_n = C + corrector_scale * f(t_n, y_n)`` at each step with a fixed number of
    Newton iterations, seeded by the explicit predictor. The implicit treatment of
    the most-recent stage gives a much larger stability region on stiff problems.
    It remains full-history, fixed-step, uniform-grid, ``jit``-traceable with a
    bounded autodiff graph, and differentiable.

    ``newton_rtol`` and ``newton_atol`` assess the final corrector residual;
    they do not change the fixed iteration count or update rule. Diagnostics
    report per-step convergence and scaled residuals, including under JIT.

    ``weight_evaluation="stable"`` evaluates the same predictor/corrector weights
    with interval moments. The default ``"direct"`` uses cancellation-safe closed
    forms, not the original subtractive arithmetic. Both preserve the Newton
    iteration rule and diagnostic criterion. Neither choice guarantees positive
    states or global accuracy.

    Provisional: targets Caputo initial value problems with ``0 < order < 1`` on a
    positive, uniform timestep grid. Adaptive stepping is a future extension.
    """

    dt: float
    order: float
    newton_iterations: int = 3
    newton_rtol: float = 1e-6
    newton_atol: float = 1e-8
    weight_evaluation: str = "direct"

    def __post_init__(self) -> None:
        _validate_dt(self.dt)
        _validate_weight_evaluation(self.weight_evaluation)
        _validate_scalar_order(self.order)
        if (
            isinstance(self.newton_iterations, bool)
            or not isinstance(self.newton_iterations, Integral)
            or int(self.newton_iterations) < 1
        ):
            msg = (
                "Expected newton_iterations >= 1 for the implicit solver, "
                f"got {self.newton_iterations}."
            )
            raise ValueError(msg)
        for name in ("newton_rtol", "newton_atol"):
            raw = getattr(self, name)
            if raw is None or isinstance(raw, (bool, complex, str, bytes)):
                msg = f"Expected finite positive {name}, got {raw}."
                raise ValueError(msg)
            dtype = getattr(raw, "dtype", None)
            if dtype is not None:
                validate_real_numeric_dtype(
                    dtype, message=f"Expected finite positive {name}, got {raw}."
                )
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                msg = f"Expected finite positive {name}, got {raw}."
                raise ValueError(msg) from exc
            if not isfinite(value) or value <= 0.0:
                msg = f"Expected finite positive {name}, got {value}."
                raise ValueError(msg)


def _setup(
    *,
    model: DynamicsFn,
    times: PyTree,
    solver: PredictorCorrector | ImplicitPredictorCorrector,
    y0: PyTree,
    params: PyTree,
    rng_key: PyTree | None,
    inputs: PyTree | None,
) -> tuple[Any, ...]:
    """Shared predictor-corrector setup: scales, indices, and seeded history."""

    jnp = get_jnp(_SOLVER_CTX)
    alpha = _validate_scalar_order(solver.order)
    n_time = int(times.shape[0])
    dt_alpha = float(solver.dt) ** alpha
    predictor_scale = dt_alpha * _rgamma1p(alpha)
    corrector_scale = predictor_scale / (alpha + 1.0)
    indices = jnp.arange(n_time)

    f0 = jnp.asarray(
        model(
            times[0],
            y0,
            params,
            rng_key=rng_key,
            inputs=_inputs_at(inputs, 0, n_time),
        )
    )
    history_dtype = jnp.result_type(y0.dtype, f0.dtype, float)
    history0 = jnp.zeros((n_time, *y0.shape), dtype=history_dtype).at[0].set(
        jnp.asarray(f0, dtype=history_dtype)
    )
    return alpha, n_time, predictor_scale, corrector_scale, indices, history0


def _pece_weights(
    step: PyTree, indices: PyTree, alpha: Any, dtype: Any
) -> tuple[PyTree, PyTree]:
    """Diethelm predictor (Adams-Bashforth) and corrector (Adams-Moulton) weights.

    Evaluate the closed forms without subtracting nearly equal powers. For
    ``0 < alpha < 1``, the normalized binomial expansions of the boundary and
    interior corrector coefficients have positive terms and ratio below ``1/2``
    and ``1/4`` respectively. Retaining degrees 28/56 and 14/28 even terms bounds
    their relative truncation below float32/float64 epsilon. This bounds series
    truncation, not floating-point accumulation or solver error.

    All inactive operands remain finite before selection, including step zero,
    lag one and masked future entries, so reverse-mode gradients stay finite.
    """

    jnp = get_jnp(_SOLVER_CTX)
    alpha_arr = jnp.asarray(alpha)
    if alpha_arr.ndim != 0:
        raise NotImplementedError("Uniform direct weights require a scalar order.")
    weight_dtype = jnp.result_type(jnp.zeros((), dtype=dtype).real, alpha_arr, float)
    a = jnp.asarray(alpha_arr, dtype=weight_dtype)
    wide = jnp.finfo(weight_dtype).bits > 32
    valid = indices < step
    lag = jnp.where(valid, (step - indices).astype(weight_dtype), 1.0)
    safe_lag = jnp.maximum(lag, 2.0)
    inv_lag = 1.0 / safe_lag

    predictor_weights = jnp.where(
        valid,
        jnp.where(
            lag == 1.0,
            1.0,
            -(safe_lag**a) * jnp.expm1(a * jnp.log1p(-inv_lag)),
        ),
        0.0,
    )

    # Boundary: sum_{k>=2} binom(1+a,k)*(-1/n)**k, normalized
    # by a*(a+1)/(2*n**2). The first-step coefficient is exactly a.
    safe_step = jnp.maximum(step.astype(weight_dtype), 2.0)
    boundary_term = jnp.ones((), dtype=weight_dtype)
    boundary_sum = boundary_term
    for k in range(3, (56 if wide else 28) + 1):
        boundary_term = boundary_term * ((k - 2.0 - a) / k) / safe_step
        boundary_sum = boundary_sum + boundary_term
    boundary = jnp.where(
        step == 1,
        a,
        0.5 * a * (a + 1.0) * safe_step ** (a - 1.0) * boundary_sum,
    )

    # Interior: even binomial terms, normalized by a*(a+1)/lag**2.
    interior_term = jnp.ones_like(safe_lag)
    interior_sum = interior_term
    for m in range(2, (28 if wide else 14) + 1):
        ratio = (2 * m - 3.0 - a) * (2 * m - 2.0 - a) / ((2 * m - 1) * (2 * m))
        interior_term = interior_term * ratio * inv_lag**2
        interior_sum = interior_sum + interior_term
    interior = jnp.where(
        lag == 1.0,
        2.0 * jnp.expm1(a * jnp.log(jnp.asarray(2.0, weight_dtype))),
        a * (a + 1.0) * safe_lag ** (a - 1.0) * interior_sum,
    )
    corrector_weights = jnp.where(
        valid,
        jnp.where(indices == 0, boundary, interior),
        0.0,
    )
    return predictor_weights, corrector_weights


_DEFAULT_PECE_WEIGHTS = _pece_weights
_DEFAULT_STABLE_PECE_WEIGHTS = _stable_pece_weights


def _resolve_uniform_weight_fn(evaluation: str) -> Any:
    import sys

    pc = sys.modules.get("hpfracc.solvers.predictor_corrector")
    if evaluation == "stable":
        facade_fn = None if pc is None else getattr(pc, "_stable_pece_weights", None)
        if facade_fn is not None and facade_fn is not _DEFAULT_STABLE_PECE_WEIGHTS:
            return facade_fn
        return _stable_pece_weights
    facade_fn = None if pc is None else getattr(pc, "_pece_weights", None)
    if facade_fn is not None and facade_fn is not _DEFAULT_PECE_WEIGHTS:
        return facade_fn
    return _pece_weights


def _history_dot(weights: PyTree, history: PyTree) -> PyTree:
    """Explicit weighted reduction along leading axis without contraction drift."""

    jnp = get_jnp(_SOLVER_CTX)
    weight_shape = (weights.shape[0],) + (1,) * (history.ndim - 1)
    return jnp.sum(weights.reshape(weight_shape) * history, axis=0)


def _simulate_explicit(
    *,
    model: DynamicsFn,
    ts: PyTree,
    solver: PredictorCorrector,
    initial_state: PyTree,
    params: PyTree,
    rng_key: PyTree | None = None,
    inputs: PyTree | None = None,
) -> SimulationResult:
    jax = get_jax(_SOLVER_CTX)
    jnp = get_jnp(_SOLVER_CTX)
    times = jnp.asarray(ts)
    _validate_time_grid(times, solver.dt)
    y0 = jnp.asarray(initial_state)
    alpha, n_time, predictor_scale, corrector_scale, indices, history0 = _setup(
        model=model,
        times=times,
        solver=solver,
        y0=y0,
        params=params,
        rng_key=rng_key,
        inputs=inputs,
    )
    evaluation = getattr(solver, "weight_evaluation", "direct")
    _validate_weight_evaluation(evaluation)
    weight_fn = _resolve_uniform_weight_fn(evaluation)

    def step_fn(history: PyTree, step: PyTree) -> tuple[PyTree, PyTree]:
        predictor_weights, corrector_weights = weight_fn(
            step, indices, alpha, history0.dtype
        )
        predicted = y0 + predictor_scale * _history_dot(predictor_weights, history)
        predicted_f = model(
            times[step],
            predicted,
            params,
            rng_key=rng_key,
            inputs=_inputs_at(inputs, step, n_time),
        )
        corrected = y0 + corrector_scale * (
            _history_dot(corrector_weights, history) + predicted_f
        )
        next_f = model(
            times[step],
            corrected,
            params,
            rng_key=rng_key,
            inputs=_inputs_at(inputs, step, n_time),
        )
        return history.at[step].set(jnp.asarray(next_f, dtype=history.dtype)), corrected

    _, tail = jax.lax.scan(step_fn, history0, jnp.arange(1, n_time))
    values = jnp.concatenate([y0[jnp.newaxis, ...], tail], axis=0)

    info = SolverInfo(
        name="predictor_corrector",
        method="caputo_pece_full_history",
        fractional_order=alpha,
        step_size=float(solver.dt),
        n_steps=int(n_time - 1),
        diagnostics={
            "history": "full",
            "grid": "uniform",
            "weight_evaluation": evaluation,
        },
    )
    return SimulationResult(ts=times, latent_state=values, solver_info=info)


def _newton_corrector(
    f_at: Any,
    known: PyTree,
    scale: Any,
    guess: PyTree,
    iterations: int,
) -> PyTree:
    """Solve ``y = known + scale * f_at(y)`` by fixed-iteration Newton."""

    jax = get_jax(_SOLVER_CTX)
    jnp = get_jnp(_SOLVER_CTX)
    shape = guess.shape
    size = int(guess.size)

    def residual(state: PyTree) -> PyTree:
        return state - known - scale * f_at(state)

    state = guess
    for _ in range(iterations):
        g = residual(state)
        jac = jax.jacobian(residual)(state).reshape(size, size)
        delta = jnp.linalg.solve(jac, g.reshape(size))
        state = state - delta.reshape(shape)
    return state


def _simulate_implicit(
    *,
    model: DynamicsFn,
    ts: PyTree,
    solver: ImplicitPredictorCorrector,
    initial_state: PyTree,
    params: PyTree,
    rng_key: PyTree | None = None,
    inputs: PyTree | None = None,
) -> SimulationResult:
    jax = get_jax(_SOLVER_CTX)
    jnp = get_jnp(_SOLVER_CTX)
    times = jnp.asarray(ts)
    _validate_time_grid(times, solver.dt)
    y0 = jnp.asarray(initial_state)
    alpha, n_time, predictor_scale, corrector_scale, indices, history0 = _setup(
        model=model,
        times=times,
        solver=solver,
        y0=y0,
        params=params,
        rng_key=rng_key,
        inputs=inputs,
    )
    iterations = int(solver.newton_iterations)
    evaluation = getattr(solver, "weight_evaluation", "direct")
    _validate_weight_evaluation(evaluation)
    weight_fn = _resolve_uniform_weight_fn(evaluation)

    def step_fn(history: PyTree, step: PyTree) -> tuple[PyTree, PyTree]:
        predictor_weights, corrector_weights = weight_fn(
            step, indices, alpha, history0.dtype
        )
        predicted = y0 + predictor_scale * _history_dot(predictor_weights, history)
        known = y0 + corrector_scale * _history_dot(corrector_weights, history)

        def f_at(state: PyTree) -> PyTree:
            return model(
                times[step],
                state,
                params,
                rng_key=rng_key,
                inputs=_inputs_at(inputs, step, n_time),
            )

        corrected = _newton_corrector(
            f_at, known, corrector_scale, predicted, iterations
        )
        next_f = f_at(corrected)
        residual = corrected - known - corrector_scale * next_f
        tolerance = solver.newton_atol + solver.newton_rtol * jnp.maximum(
            jnp.abs(corrected), jnp.abs(known)
        )
        scaled = jnp.max(jnp.abs(residual) / tolerance, initial=0.0)
        finite = (
            jnp.all(jnp.isfinite(corrected))
            & jnp.all(jnp.isfinite(known))
            & jnp.all(jnp.isfinite(next_f))
            & jnp.all(jnp.isfinite(tolerance))
            & jnp.isfinite(scaled)
        )
        scaled = jax.lax.stop_gradient(jnp.where(finite, scaled, jnp.inf))
        return (
            history.at[step].set(jnp.asarray(next_f, dtype=history.dtype)),
            (corrected, scaled, finite),
        )

    _, (tail, residuals, finite_steps) = jax.lax.scan(
        step_fn, history0, jnp.arange(1, n_time)
    )
    values = jnp.concatenate([y0[jnp.newaxis, ...], tail], axis=0)

    converged_steps = residuals <= 1.0
    failure_count = jnp.sum(~converged_steps)
    failures = _maybe_concrete_int(failure_count)
    warnings = ()
    if failures is not None and failures > 0:
        warnings = (
            f"Implicit Newton corrector failed residual tolerances on {failures} "
            "step(s); inspect the diagnostics before using this trajectory. "
            "The solver retained its fixed iteration count and did not retry.",
        )

    info = SolverInfo(
        name="implicit_predictor_corrector",
        method="caputo_implicit_adams_moulton",
        fractional_order=alpha,
        step_size=float(solver.dt),
        n_steps=int(n_time - 1),
        diagnostics={
            "history": "full",
            "grid": "uniform",
            "scheme": "implicit",
            "weight_evaluation": evaluation,
            "newton_iterations": iterations,
            "newton_rtol": float(solver.newton_rtol),
            "newton_atol": float(solver.newton_atol),
            "newton_converged": _diagnostic_value(jnp.all(converged_steps)),
            "newton_failure_count": _diagnostic_value(failure_count),
            "newton_nonfinite_count": _diagnostic_value(jnp.sum(~finite_steps)),
            "newton_step_converged": _diagnostic_value(converged_steps),
            "newton_scaled_residuals": _diagnostic_value(residuals),
            "newton_max_scaled_residual": _diagnostic_value(
                jnp.max(residuals, initial=0.0)
            ),
        },
        warnings=warnings,
    )
    return SimulationResult(ts=times, latent_state=values, solver_info=info)
