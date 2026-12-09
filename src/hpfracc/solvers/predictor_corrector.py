"""Fixed-step, non-uniform, and adaptive Caputo predictor-corrector solvers."""

from __future__ import annotations

from hpfracc._backend import safe_pow as _safe_pow
from hpfracc.solvers._adaptive import (
    AdaptivePredictorCorrector as AdaptivePredictorCorrector,
)
from hpfracc.solvers._adaptive import (
    _adaptive_pc_at as _adaptive_pc_at,
)
from hpfracc.solvers._adaptive import (
    _simulate_adaptive as _simulate_adaptive,
)
from hpfracc.solvers._nonuniform import (
    NonUniformPredictorCorrector as NonUniformPredictorCorrector,
)
from hpfracc.solvers._nonuniform import (
    _nonuniform_pece_weights as _nonuniform_pece_weights,
)
from hpfracc.solvers._nonuniform import (
    _simulate_nonuniform as _simulate_nonuniform,
)
from hpfracc.solvers._uniform import (
    ImplicitPredictorCorrector as ImplicitPredictorCorrector,
)
from hpfracc.solvers._uniform import (
    PredictorCorrector as PredictorCorrector,
)
from hpfracc.solvers._uniform import (
    _history_dot as _history_dot,
)
from hpfracc.solvers._uniform import (
    _newton_corrector as _newton_corrector,
)
from hpfracc.solvers._uniform import (
    _pece_weights as _pece_weights,
)
from hpfracc.solvers._uniform import (
    _setup as _setup,
)
from hpfracc.solvers._uniform import (
    _simulate_explicit as _simulate_explicit,
)
from hpfracc.solvers._uniform import (
    _simulate_implicit as _simulate_implicit,
)
from hpfracc.solvers._validation import (
    _diagnostic_value as _diagnostic_value,
)
from hpfracc.solvers._validation import (
    _inputs_at as _inputs_at,
)
from hpfracc.solvers._validation import (
    _maybe_concrete_bool as _maybe_concrete_bool,
)
from hpfracc.solvers._validation import (
    _maybe_concrete_int as _maybe_concrete_int,
)
from hpfracc.solvers._validation import (
    _validate_dt as _validate_dt,
)
from hpfracc.solvers._validation import (
    _validate_increasing_grid as _validate_increasing_grid,
)
from hpfracc.solvers._validation import (
    _validate_scalar_order as _validate_scalar_order,
)
from hpfracc.solvers._validation import (
    _validate_time_grid as _validate_time_grid,
)
from hpfracc.solvers._weights import (
    _stable_pece_weights as _stable_pece_weights,
)
from hpfracc.solvers._weights import (
    _validate_weight_evaluation as _validate_weight_evaluation,
)
from hpfracc.solvers.base import SimulationResult
from hpfracc.solvers.bounded_forcing import (
    AdaptiveForcingQuadrature,
    _simulate_bounded_forcing,
)
from hpfracc.typing import DynamicsFn, PyTree

__all__ = [
    "AdaptivePredictorCorrector",
    "ImplicitPredictorCorrector",
    "NonUniformPredictorCorrector",
    "PredictorCorrector",
    "_safe_pow",
    "simulate",
]


def simulate(
    *,
    model: DynamicsFn,
    ts: PyTree,
    solver: PredictorCorrector
    | ImplicitPredictorCorrector
    | NonUniformPredictorCorrector
    | AdaptivePredictorCorrector
    | AdaptiveForcingQuadrature,
    initial_state: PyTree,
    params: PyTree,
    rng_key: PyTree | None = None,
    inputs: PyTree | None = None,
) -> SimulationResult:
    """Simulate a Caputo FDE with a predictor-corrector method.

    The full-history Diethelm recurrence is evaluated with a single
    ``jax.lax.scan`` over a preallocated history buffer rather than a Python loop.
    This keeps the method ``jax.jit``-traceable and gives a bounded autodiff graph
    whose size does not grow with the number of time steps. The compute cost
    remains ``O(n**2)`` because each step weights the full history.

    With a :class:`PredictorCorrector` the explicit one-pass PECE method is used;
    with an :class:`ImplicitPredictorCorrector` the corrector equation is solved
    implicitly (fixed-iteration Newton) for a much larger stability region on stiff
    problems; with a :class:`NonUniformPredictorCorrector` the variable-step
    fractional Adams weights are built from the (non-uniform) ``ts`` node spacings;
    with an :class:`AdaptivePredictorCorrector` the step size is chosen on the fly
    from a step-doubling local-error estimate (``ts`` then supplies only the
    integration bounds ``(ts[0], ts[-1])``).

    :class:`AdaptiveForcingQuadrature` requires a ``BoundedForcing`` model and
    controls a conditional nodal interpolation-error envelope for prescribed
    time forcing. It does not support general state-dependent dynamics.
    """

    if isinstance(solver, AdaptiveForcingQuadrature):
        return _simulate_bounded_forcing(
            model=model,
            ts=ts,
            solver=solver,
            initial_state=initial_state,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
    if isinstance(solver, AdaptivePredictorCorrector):
        return _simulate_adaptive(
            model=model,
            ts=ts,
            solver=solver,
            initial_state=initial_state,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
    if isinstance(solver, ImplicitPredictorCorrector):
        return _simulate_implicit(
            model=model,
            ts=ts,
            solver=solver,
            initial_state=initial_state,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
    if isinstance(solver, NonUniformPredictorCorrector):
        return _simulate_nonuniform(
            model=model,
            ts=ts,
            solver=solver,
            initial_state=initial_state,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
    return _simulate_explicit(
        model=model,
        ts=ts,
        solver=solver,
        initial_state=initial_state,
        params=params,
        rng_key=rng_key,
        inputs=inputs,
    )
