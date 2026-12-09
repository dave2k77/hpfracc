"""Shared solver input, order, grid, and diagnostic helpers."""

from __future__ import annotations

from math import isfinite
from typing import Any

from hpfracc._backend import (
    get_jax,
    get_jnp,
    is_tracer_conversion_error,
    validate_positive_dt,
    validate_real_numeric_dtype,
)
from hpfracc.ops.orders import as_order
from hpfracc.typing import PyTree

_SOLVER_CTX = "hpfracc.solvers numerical solvers"


def _maybe_concrete_int(value: Any) -> int | None:
    """``int(value)`` when concrete, else ``None`` (e.g. a tracer under ``jit``)."""

    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return None
        raise


def _maybe_concrete_bool(value: Any) -> bool | None:
    """``bool(value)`` when concrete, else ``None`` (e.g. a tracer under ``jit``)."""

    try:
        return bool(value)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return None
        raise


def _diagnostic_value(value: Any) -> Any:
    """Export scalar/vector diagnostics eagerly, preserving arrays under JIT.

    Non-finite floating values become JSON null eagerly; their corresponding
    failure flags remain explicit. Traced values retain their fixed shape and
    dtype so callers can return diagnostics from compiled simulations.
    """

    import numpy as np

    try:
        concrete = np.asarray(value).tolist()
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return value
        raise

    def finite_or_none(item: Any) -> Any:
        return None if isinstance(item, float) and not isfinite(item) else item

    if isinstance(concrete, list):
        return [finite_or_none(item) for item in concrete]
    return finite_or_none(concrete)


def _inputs_at(inputs: PyTree | None, index: int, n_time: int) -> PyTree | None:
    if inputs is None:
        return None

    jax = get_jax(_SOLVER_CTX)
    jnp = get_jnp(_SOLVER_CTX)

    def maybe_index(leaf: Any) -> Any:
        value = jnp.asarray(leaf)
        if n_time > 1 and value.ndim > 0 and value.shape[0] == n_time:
            return value[index]
        return leaf

    return jax.tree_util.tree_map(maybe_index, inputs)


def _validate_scalar_order(order: Any) -> Any:
    """Validate scalar fractional order ``0 < order < 1`` with lazy JAX support."""

    alpha = as_order(order)
    ndim = getattr(alpha, "ndim", None)
    if ndim is None:
        import numpy as np

        try:
            ndim = np.ndim(alpha)
        except Exception:
            ndim = get_jnp(_SOLVER_CTX).asarray(alpha).ndim
    if ndim != 0:
        msg = (
            "Deterministic solvers support only a scalar fractional order in "
            f"v0.1; got order with ndim={ndim}."
        )
        raise NotImplementedError(msg)
    return alpha


def _validate_dt(dt: float) -> None:
    validate_positive_dt(dt)


def _validate_increasing_grid(times: Any) -> None:
    """Validate a (possibly non-uniform) time grid: 1-D, real, strictly increasing.

    Static shape and real-dtype checks always run; the finite / strictly-increasing
    checks run on a concrete ``numpy`` view and are skipped under tracing,
    mirroring :func:`_validate_time_grid`.
    """

    if times.ndim != 1:
        msg = "Expected a one-dimensional time grid."
        raise ValueError(msg)
    if times.shape[0] < 1:
        msg = "Expected at least one time sample."
        raise ValueError(msg)
    validate_real_numeric_dtype(
        times.dtype, message="Expected real numeric time nodes."
    )

    try:
        import numpy as np

        concrete = np.asarray(times)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return
        msg = "Expected real numeric time nodes."
        raise ValueError(msg) from exc
    validate_real_numeric_dtype(
        concrete.dtype, message="Expected real numeric time nodes."
    )
    if not np.all(np.isfinite(concrete)):
        msg = "Expected finite time nodes."
        raise ValueError(msg)
    if not np.all(concrete[1:] > concrete[:-1]):
        msg = "Expected a strictly increasing time grid."
        raise ValueError(msg)


def _validate_time_grid(times: Any, dt: float) -> None:
    _validate_increasing_grid(times)
    if times.shape[0] == 1:
        return

    try:
        import numpy as np

        concrete_times = np.asarray(times)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return
        msg = "Expected real numeric time nodes."
        raise ValueError(msg) from exc

    # Tolerate floating-point grid-construction error (a few ULPs of the largest
    # time), scaled to the working dtype, but still reject genuinely non-uniform
    # grids. A fixed atol=1e-8 is below float32 grid resolution and wrongly
    # rejects large uniform grids built in the default single precision.
    dtype = concrete_times.dtype
    eps = float(np.finfo(dtype).eps) if np.issubdtype(dtype, np.floating) else 0.0
    scale = max(
        abs(float(concrete_times[0])), abs(float(concrete_times[-1])), abs(float(dt))
    )
    atol = 16.0 * eps * scale

    if np.issubdtype(dtype, np.integer):
        # Python integers prevent subtraction overflow without rounding original
        # nodes to floats before their (potentially tiny) differences.
        diffs = np.diff(concrete_times.astype(object)).astype(float)
    else:
        diffs = np.diff(concrete_times)
    if not np.allclose(diffs, diffs[0], rtol=1e-5, atol=atol):
        msg = "Expected a uniform time grid."
        raise ValueError(msg)
    if not np.isclose(float(diffs[0]), float(dt), rtol=1e-5, atol=atol):
        msg = (
            "Expected solver dt to match time-grid spacing; "
            f"got dt={dt} and spacing={float(diffs[0])}."
        )
        raise ValueError(msg)
