"""Fractional-order validation primitives."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from typing import Any


def _is_tracer_conversion_error(exc: Exception) -> bool:
    """Return True for JAX TracerArrayConversionError without importing JAX."""

    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return False
    tracer_err = getattr(
        getattr(jax_mod, "errors", None), "TracerArrayConversionError", None
    )
    return tracer_err is not None and isinstance(exc, tracer_err)


def _reject_disallowed_dtype(dtype: Any, alpha: Any) -> None:
    import numpy as np

    np_dtype = np.dtype(dtype)
    if (
        np.issubdtype(np_dtype, np.complexfloating)
        or np.issubdtype(np_dtype, np.bool_)
        or not np.issubdtype(np_dtype, np.number)
    ):
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class FractionalOrder:
    """Scalar fractional order for v0.1 operators.

    v0.1 supports scalar orders in the open interval ``0 < alpha < 1``.
    Vector, field-valued, or trainable order structures are future extensions.
    """

    alpha: float

    def __post_init__(self) -> None:
        validate_order(self.alpha)


def validate_order(alpha: float) -> float:
    """Validate and return a scalar fractional order."""

    if alpha is None or isinstance(alpha, (bool, complex, str, bytes)):
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg)
    dtype = getattr(alpha, "dtype", None)
    if dtype is not None:
        _reject_disallowed_dtype(dtype, alpha)
    try:
        value = float(alpha)
    except (TypeError, ValueError) as exc:
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg) from exc
    if not math.isfinite(value) or not 0.0 < value < 1.0:
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg)
    return value


def as_order(alpha: Any) -> Any:
    """Return ``alpha`` for use in a differentiable numerical path.

    Unlike :func:`validate_order`, this does **not** coerce ``alpha`` to a Python
    ``float``: doing so would break ``jax.grad`` with respect to the fractional
    order, since a traced value cannot be converted to a concrete ``float``. The
    open-interval constraint is still enforced eagerly whenever ``alpha`` is
    concrete; under tracing (e.g. inside ``jax.grad``/``jax.jit``) the check is
    skipped and the constraint is assumed to hold, as it is enforced at eager
    construction sites (``FractionalOrder``, the solver config, and concrete
    operator calls).

    ``alpha`` may be a scalar **or** an array of per-state fractional orders. For
    an array, *every* entry must lie in the open interval ``(0, 1)``; the same
    elementwise check is skipped under tracing.
    """

    import numpy as np

    if alpha is None or isinstance(alpha, (bool, complex, str, bytes)):
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg)

    dtype = getattr(alpha, "dtype", None)
    if dtype is not None:
        _reject_disallowed_dtype(dtype, alpha)
    shape = getattr(alpha, "shape", None)
    if shape is not None and math.prod(shape) == 0:
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg)

    try:
        # Coerce without dtype=float first so complex/non-numeric inputs do not
        # emit ComplexWarning or silently truncate imaginary parts.
        raw = np.asarray(alpha)
    except (TypeError, ValueError) as exc:
        if _is_tracer_conversion_error(exc):
            return alpha
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg) from exc

    if raw.size == 0:
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg)
    _reject_disallowed_dtype(raw.dtype, alpha)

    concrete = np.asarray(raw, dtype=float)
    if not np.all(np.isfinite(concrete) & (concrete > 0.0) & (concrete < 1.0)):
        msg = f"Expected fractional order in the open interval (0, 1), got {alpha}."
        raise ValueError(msg)
    return alpha

