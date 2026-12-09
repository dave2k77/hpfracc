"""Private pytree flattening, validation, and JSON-export helpers for hp.prob."""

from __future__ import annotations

from math import isfinite
from numbers import Integral
from typing import Any

from hpfracc._backend import (
    get_jax,
    get_jnp,
    is_tracer_conversion_error,
    validate_real_numeric_dtype,
)
from hpfracc.typing import PyTree


def _validate_positive_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
        raise ValueError(f"Expected positive integer {name}, got {value!r}.")
    return int(value)


def _validate_nonnegative_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 0:
        raise ValueError(f"Expected non-negative integer {name}, got {value!r}.")
    return int(value)


def _validate_finite_float(
    value: Any,
    *,
    name: str,
    positive: bool = False,
    nonnegative: bool = False,
    unit_open: bool = False,
) -> float:
    if value is None or isinstance(value, (bool, complex, str, bytes)):
        raise ValueError(f"Expected finite real {name}, got {value!r}.")
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Expected finite real {name}, got {value!r}.") from exc
    if not isfinite(scalar):
        raise ValueError(f"Expected finite real {name}, got {value!r}.")
    if positive and not scalar > 0.0:
        raise ValueError(f"Expected positive finite {name}, got {value!r}.")
    if nonnegative and scalar < 0.0:
        raise ValueError(f"Expected non-negative finite {name}, got {value!r}.")
    if unit_open and not 0.0 < scalar < 1.0:
        raise ValueError(f"Expected {name} in (0, 1), got {value!r}.")
    return scalar


def _ravel_real_pytree(params: PyTree, *, ctx: str) -> tuple[Any, Any]:
    """Validate real numeric pytree leaves, preserve float32, and flatten."""

    jax, jnp = get_jax(ctx), get_jnp(ctx)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    if not leaves:
        raise ValueError(f"Expected non-empty real numeric pytree for {ctx}.")

    msg = f"Expected real numeric pytree leaves for {ctx}."
    cast_leaves = []
    for leaf in leaves:
        if leaf is None or isinstance(leaf, (bool, complex, str, bytes)):
            raise ValueError(msg)
        dtype = getattr(leaf, "dtype", None)
        if dtype is None:
            try:
                arr = jnp.asarray(leaf)
            except (TypeError, ValueError) as exc:
                raise ValueError(msg) from exc
            validate_real_numeric_dtype(arr.dtype, message=msg)
        else:
            validate_real_numeric_dtype(dtype, message=msg)
            arr = jnp.asarray(leaf)
        target_dtype = jnp.result_type(arr.dtype, float)
        cast_leaves.append(jnp.asarray(arr, dtype=target_dtype))

    from jax.flatten_util import ravel_pytree

    typed_params = jax.tree_util.tree_unflatten(treedef, cast_leaves)
    flat_vec, unravel = ravel_pytree(typed_params)
    if flat_vec.size == 0:
        raise ValueError(f"Expected non-empty real numeric pytree for {ctx}.")
    return flat_vec, unravel


def _split_key_grid(rng_key: Any, rows: int, cols: int, *, ctx: str) -> Any:
    """Split ``rng_key`` into a ``(rows, cols, ...)`` grid preserving key shape."""

    jax = get_jax(ctx)
    keys = jax.random.split(rng_key, rows * cols)
    return keys.reshape((rows, cols, *keys.shape[1:]))


def _sanitize_nested_floats(value: Any) -> Any:
    if isinstance(value, float):
        return None if not isfinite(value) else value
    if isinstance(value, list):
        return [_sanitize_nested_floats(item) for item in value]
    return value


def _export_pytree(value: Any) -> Any:
    """Recursively convert a pytree/array payload into JSON-compatible Python data."""

    import numpy as np

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if not isfinite(value) else float(value)
    if isinstance(value, dict):
        return {str(k): _export_pytree(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_export_pytree(v) for v in value]

    try:
        arr = np.asarray(value)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return value
        raise
    if arr.ndim == 0:
        item = arr.item()
        if isinstance(item, float) and not isfinite(item):
            return None
        return item
    return _sanitize_nested_floats(arr.tolist())
