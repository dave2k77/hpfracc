"""Internal lazy-JAX backend and shared numerical validation helpers."""

from __future__ import annotations

import sys
from math import isfinite
from typing import Any


def get_jax(context: str = "numerical computations") -> Any:
    """Import and return ``jax`` lazily, raising a clear error if missing."""

    try:
        import jax
    except ModuleNotFoundError as exc:
        msg = (
            f"JAX is required for {context}. Install the package with its "
            "runtime dependencies before calling this function."
        )
        raise ModuleNotFoundError(msg) from exc
    return jax


def get_jnp(context: str = "numerical computations") -> Any:
    """Import and return ``jax.numpy`` lazily, raising a clear error if missing."""

    try:
        import jax.numpy as jnp
    except ModuleNotFoundError as exc:
        msg = (
            f"JAX is required for {context}. Install the package with its "
            "runtime dependencies before calling this function."
        )
        raise ModuleNotFoundError(msg) from exc
    return jnp


def is_tracer_conversion_error(exc: Exception) -> bool:
    """Return True for JAX tracer conversion/concretization errors lazily."""

    jax_mod = sys.modules.get("jax")
    if jax_mod is None:
        return False
    errors_mod = getattr(jax_mod, "errors", None)
    if errors_mod is None:
        return False
    for name in ("TracerArrayConversionError", "ConcretizationTypeError"):
        err_cls = getattr(errors_mod, name, None)
        if err_cls is not None and isinstance(exc, err_cls):
            return True
    return False


def validate_real_numeric_dtype(dtype: Any, *, message: str) -> None:
    """Raise ``ValueError`` if ``dtype`` is complex, boolean, or non-numeric."""

    import numpy as np

    np_dtype = np.dtype(dtype)
    if (
        np.issubdtype(np_dtype, np.complexfloating)
        or np.issubdtype(np_dtype, np.bool_)
        or not np.issubdtype(np_dtype, np.number)
    ):
        raise ValueError(message)


def validate_positive_dt(dt: Any) -> None:
    """Validate a finite positive uniform timestep ``dt``."""

    msg = f"Expected finite positive uniform timestep dt, got {dt}."
    if dt is None or isinstance(dt, (bool, complex, str, bytes)):
        raise ValueError(msg)
    dtype = getattr(dt, "dtype", None)
    if dtype is not None:
        validate_real_numeric_dtype(dtype, message=msg)
    try:
        dt_val = float(dt)
    except (TypeError, ValueError) as exc:
        raise ValueError(msg) from exc
    if not isfinite(dt_val) or not dt_val > 0.0:
        raise ValueError(msg)


def safe_pow(base: Any, exp: Any) -> Any:
    """Evaluate ``base ** exp`` with finite gradients where ``base == 0``.

    For a positive exponent the forward value is ``0`` at ``base == 0``, while
    plain ``base ** exp`` differentiates through ``exp * log(base)`` and yields
    a ``NaN`` cotangent there. The double-``where`` preserves the working dtype
    and keeps masked-branch gradients finite. Assumes ``exp > 0``.
    """

    jnp = get_jnp("power evaluations")
    base_arr = jnp.asarray(base)
    out_dtype = jnp.result_type(base_arr, exp, float)
    base_typed = jnp.asarray(base_arr, dtype=out_dtype)
    exp_typed = jnp.asarray(exp, dtype=out_dtype)
    one = jnp.asarray(1.0, dtype=out_dtype)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    safe_base = jnp.where(base_typed > 0, base_typed, one)
    return jnp.where(base_typed > 0, safe_base**exp_typed, zero)
