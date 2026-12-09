"""Non-uniform / graded-mesh Caputo predictor-corrector solver."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.ops._quadrature import _power_interval_moments, _time_difference
from hpfracc.ops._special import _rgamma1p
from hpfracc.solvers._uniform import _history_dot
from hpfracc.solvers._validation import (
    _inputs_at,
    _validate_increasing_grid,
    _validate_scalar_order,
)
from hpfracc.solvers.base import SimulationResult, SolverInfo
from hpfracc.typing import DynamicsFn, PyTree

_SOLVER_CTX = "hpfracc.solvers numerical solvers"


@dataclass(frozen=True, slots=True)
class NonUniformPredictorCorrector:
    """Configuration for the explicit Caputo PECE solver on a **non-uniform** grid.

    Unlike :class:`PredictorCorrector` (uniform timestep ``dt``), this uses the
    variable-step fractional Adams-Bashforth-Moulton weights built from the actual
    node spacings of ``ts``, so any strictly-increasing time grid is admissible. On
    an equispaced grid it reduces exactly to :class:`PredictorCorrector`. Its
    purpose is a-priori graded meshes ``t_j = T (j/N)**r`` clustered near ``t=0``,
    which recover the accuracy a uniform grid loses to the solution's weak
    ``t**order`` singularity at the origin.

    There is no ``dt``: the grid is taken from the ``ts`` passed to
    :func:`simulate`. Provisional; explicit one-pass PECE, full-history,
    ``jit``-traceable with a bounded autodiff graph, and differentiable.
    """

    order: float

    def __post_init__(self) -> None:
        _validate_scalar_order(self.order)


def _nonuniform_pece_weights(
    step: PyTree, times: PyTree, indices: PyTree, alpha: PyTree, dtype: PyTree
) -> tuple[PyTree, PyTree, PyTree]:
    """Variable-step fractional Adams predictor/corrector weights at node ``step``.

    Returns ``(predictor_weights, corrector_weights, diagonal_weight)``, each
    already scaled by ``1 / Gamma(alpha) = alpha * _rgamma1p(alpha)``.
    """

    jnp = get_jnp(_SOLVER_CTX)
    weight_dtype = jnp.result_type(jnp.zeros((), dtype=dtype).real, alpha, float)
    a = jnp.asarray(alpha, dtype=weight_dtype)
    t_n = times[step]
    t_next = jnp.concatenate([times[1:], times[-1:]])  # t_{j+1}; last is masked
    a_upper = _time_difference(t_n, times).astype(weight_dtype)  # A_j = t_n - t_j
    b_upper = _time_difference(t_n, t_next).astype(weight_dtype)  # B_j = t_n - t_{j+1}
    spacing = _time_difference(t_next, times).astype(weight_dtype)  # h_j

    valid = indices < step  # interval j is used iff j < step
    predictor, i0, i1 = _power_interval_moments(
        a_upper, b_upper, spacing, a, valid
    )

    # Node j collects I0[j] (left endpoint of interval j) and I1[j-1] (right
    # endpoint of interval j-1). The diagonal node ``step`` keeps I1[step-1].
    i1_shifted = jnp.concatenate([jnp.zeros_like(i1[:1]), i1[:-1]])
    corrector = i0 + i1_shifted
    diagonal = i1[step - 1]

    inv_gamma = a * _rgamma1p(a)
    return predictor * inv_gamma, corrector * inv_gamma, diagonal * inv_gamma


_DEFAULT_NONUNIFORM_PECE_WEIGHTS = _nonuniform_pece_weights


def _resolve_nonuniform_weight_fn() -> Any:
    import sys

    pc = sys.modules.get("hpfracc.solvers.predictor_corrector")
    facade_fn = None if pc is None else getattr(pc, "_nonuniform_pece_weights", None)
    if facade_fn is not None and facade_fn is not _DEFAULT_NONUNIFORM_PECE_WEIGHTS:
        return facade_fn
    return _nonuniform_pece_weights


def _simulate_nonuniform(
    *,
    model: DynamicsFn,
    ts: PyTree,
    solver: NonUniformPredictorCorrector,
    initial_state: PyTree,
    params: PyTree,
    rng_key: PyTree | None = None,
    inputs: PyTree | None = None,
) -> SimulationResult:
    jax = get_jax(_SOLVER_CTX)
    jnp = get_jnp(_SOLVER_CTX)
    times = jnp.asarray(ts)
    _validate_increasing_grid(times)
    y0 = jnp.asarray(initial_state)
    alpha = _validate_scalar_order(solver.order)
    n_time = int(times.shape[0])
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

    weight_fn = _resolve_nonuniform_weight_fn()

    def step_fn(history: PyTree, step: PyTree) -> tuple[PyTree, PyTree]:
        predictor_weights, corrector_weights, diagonal = weight_fn(
            step, times, indices, alpha, history0.dtype
        )
        predicted = y0 + _history_dot(predictor_weights, history)
        predicted_f = model(
            times[step],
            predicted,
            params,
            rng_key=rng_key,
            inputs=_inputs_at(inputs, step, n_time),
        )
        corrected = (
            y0 + _history_dot(corrector_weights, history) + diagonal * predicted_f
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
        name="nonuniform_predictor_corrector",
        method="caputo_pece_nonuniform",
        fractional_order=alpha,
        step_size=None,
        n_steps=int(n_time - 1),
        diagnostics={"history": "full", "grid": "nonuniform"},
    )
    return SimulationResult(ts=times, latent_state=values, solver_info=info)
