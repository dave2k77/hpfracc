"""Pure-JAX pytree optimizers and Optax-compatible duck-typing wrappers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Any, NamedTuple

from hpfracc._backend import get_jax, get_jnp
from hpfracc.typing import PyTree

_OPT_CTX = "hpfracc.train optimizers"


class SGDState(NamedTuple):
    """Pytree state for pure-JAX SGD/momentum optimization."""

    step: Any
    velocity: PyTree


class AdamState(NamedTuple):
    """Pytree state for pure-JAX Adam optimization."""

    step: Any
    first_moment: PyTree
    second_moment: PyTree


@dataclass(frozen=True, slots=True)
class Optimizer:
    """Stateless pure-JAX optimizer interface matching Optax ``(init, update)``."""

    init: Callable[[PyTree], PyTree]
    update: Callable[[PyTree, PyTree, PyTree | None], tuple[PyTree, PyTree]]
    name: str = "custom"


def _validate_positive_float(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected positive finite {name}, got {value!r}.")
    scalar = float(value)
    if not isfinite(scalar) or not scalar > 0.0:
        raise ValueError(f"Expected positive finite {name}, got {value!r}.")
    return scalar


def _validate_unit_interval_float(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected {name} in [0, 1), got {value!r}.")
    scalar = float(value)
    if not isfinite(scalar) or scalar < 0.0 or scalar >= 1.0:
        raise ValueError(f"Expected {name} in [0, 1), got {value!r}.")
    return scalar


def _validate_nonnegative_float(value: float, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected non-negative finite {name}, got {value!r}.")
    scalar = float(value)
    if not isfinite(scalar) or scalar < 0.0:
        raise ValueError(f"Expected non-negative finite {name}, got {value!r}.")
    return scalar


def apply_updates(params: PyTree, updates: PyTree) -> PyTree:
    """Apply additive pytree parameter updates ``params + updates``."""

    jax = get_jax(_OPT_CTX)
    return jax.tree_util.tree_map(lambda p, u: p + u, params, updates)


def _tree_l2_norm(tree: PyTree) -> Any:
    """Compute the global Euclidean norm of a pytree, preserving leaf precision."""

    jax, jnp = get_jax(_OPT_CTX), get_jnp(_OPT_CTX)
    leaves = jax.tree_util.tree_leaves(tree)
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float32)

    work_dtypes = [
        jnp.result_type(jnp.asarray(leaf).real.dtype, jnp.float32) for leaf in leaves
    ]
    acc_dtype = work_dtypes[0]
    for dt in work_dtypes[1:]:
        acc_dtype = jnp.result_type(acc_dtype, dt)
    sq_norm = jnp.asarray(0.0, dtype=acc_dtype)
    for leaf in leaves:
        arr = jnp.asarray(leaf)
        mag_sq = jnp.sum(jnp.real(arr * jnp.conj(arr)))
        sq_norm = sq_norm + jnp.asarray(mag_sq, dtype=acc_dtype)
    return jnp.sqrt(sq_norm)


def clip_by_global_norm(grads: PyTree, max_norm: float) -> PyTree:
    """Scale gradient pytree by ``max_norm / global_l2_norm`` when exceeded."""

    limit = _validate_positive_float(max_norm, name="max_norm")
    jax, jnp = get_jax(_OPT_CTX), get_jnp(_OPT_CTX)
    leaves = jax.tree_util.tree_leaves(grads)
    if not leaves:
        return grads

    norm = _tree_l2_norm(grads)
    acc_dtype = norm.dtype
    one = jnp.asarray(1.0, dtype=acc_dtype)
    limit_arr = jnp.asarray(limit, dtype=acc_dtype)
    safe_norm = jnp.where(norm > jnp.asarray(0.0, dtype=acc_dtype), norm, one)
    scale = jnp.where(norm > limit_arr, limit_arr / safe_norm, one)
    return jax.tree_util.tree_map(
        lambda g: (
            jnp.asarray(g)
            * jnp.asarray(
                scale,
                dtype=jnp.result_type(jnp.asarray(g).real.dtype, acc_dtype),
            ).astype(jnp.asarray(g).dtype)
        ),
        grads,
    )


def _decay_and_clip_grads(
    grads: PyTree,
    params: PyTree | None,
    *,
    weight_decay: float,
    grad_clip_norm: float | None,
) -> PyTree:
    jax, jnp = get_jax(_OPT_CTX), get_jnp(_OPT_CTX)
    effective = grads
    if grad_clip_norm is not None:
        effective = clip_by_global_norm(effective, grad_clip_norm)
    if weight_decay > 0.0 and params is not None:
        effective = jax.tree_util.tree_map(
            lambda g, p: (
                g
                + jnp.asarray(
                    weight_decay,
                    dtype=jnp.result_type(jnp.asarray(g).dtype, float),
                )
                * p
            ),
            effective,
            params,
        )
    return effective


def sgd(
    learning_rate: float = 1e-2,
    *,
    momentum: float = 0.0,
    weight_decay: float = 0.0,
    grad_clip_norm: float | None = None,
) -> Optimizer:
    """Create a pure-JAX SGD (optional momentum and L2 weight decay) optimizer."""

    lr = _validate_positive_float(learning_rate, name="learning_rate")
    mom = _validate_unit_interval_float(momentum, name="momentum")
    wd = _validate_nonnegative_float(weight_decay, name="weight_decay")
    clip = (
        _validate_positive_float(grad_clip_norm, name="grad_clip_norm")
        if grad_clip_norm is not None
        else None
    )

    def init_fn(params: PyTree) -> SGDState:
        jax, jnp = get_jax(_OPT_CTX), get_jnp(_OPT_CTX)
        velocity = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p), params)
        return SGDState(step=jnp.asarray(0, dtype=jnp.int32), velocity=velocity)

    def update_fn(
        grads: PyTree,
        state: SGDState,
        params: PyTree | None = None,
    ) -> tuple[PyTree, SGDState]:
        jax, jnp = get_jax(_OPT_CTX), get_jnp(_OPT_CTX)
        effective = _decay_and_clip_grads(
            grads, params, weight_decay=wd, grad_clip_norm=clip
        )
        next_step = state.step + jnp.asarray(1, dtype=state.step.dtype)

        if mom > 0.0:
            next_velocity = jax.tree_util.tree_map(
                lambda v, g: (
                    jnp.asarray(mom, dtype=jnp.result_type(jnp.asarray(g).dtype, float))
                    * v
                    + g
                ),
                state.velocity,
                effective,
            )
            direction = next_velocity
        else:
            next_velocity = state.velocity
            direction = effective

        updates = jax.tree_util.tree_map(
            lambda d: (
                -jnp.asarray(lr, dtype=jnp.result_type(jnp.asarray(d).dtype, float)) * d
            ),
            direction,
        )
        return updates, SGDState(step=next_step, velocity=next_velocity)

    return Optimizer(init=init_fn, update=update_fn, name="sgd")


def adam(
    learning_rate: float = 1e-2,
    *,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    grad_clip_norm: float | None = None,
) -> Optimizer:
    """Create a pure-JAX bias-corrected Adam (optional decoupled decay) optimizer."""

    lr = _validate_positive_float(learning_rate, name="learning_rate")
    beta1 = _validate_unit_interval_float(b1, name="b1")
    beta2 = _validate_unit_interval_float(b2, name="b2")
    epsilon = _validate_positive_float(eps, name="eps")
    wd = _validate_nonnegative_float(weight_decay, name="weight_decay")
    clip = (
        _validate_positive_float(grad_clip_norm, name="grad_clip_norm")
        if grad_clip_norm is not None
        else None
    )

    def init_fn(params: PyTree) -> AdamState:
        jax, jnp = get_jax(_OPT_CTX), get_jnp(_OPT_CTX)
        zeros_m = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p), params)
        zeros_v = jax.tree_util.tree_map(
            lambda p: jnp.zeros(
                jnp.asarray(p).shape,
                dtype=jnp.result_type(jnp.asarray(p).real.dtype, float),
            ),
            params,
        )
        return AdamState(
            step=jnp.asarray(0, dtype=jnp.int32),
            first_moment=zeros_m,
            second_moment=zeros_v,
        )

    def update_fn(
        grads: PyTree,
        state: AdamState,
        params: PyTree | None = None,
    ) -> tuple[PyTree, AdamState]:
        jax, jnp = get_jax(_OPT_CTX), get_jnp(_OPT_CTX)
        clipped = clip_by_global_norm(grads, clip) if clip is not None else grads
        next_step = state.step + jnp.asarray(1, dtype=state.step.dtype)

        def _update_leaf(g: Any, m: Any, v: Any) -> tuple[Any, Any, Any]:
            g_arr = jnp.asarray(g)
            work_dtype = jnp.result_type(g_arr.real.dtype, float)
            c_b1 = jnp.asarray(beta1, dtype=work_dtype)
            c_b2 = jnp.asarray(beta2, dtype=work_dtype)
            c_one = jnp.asarray(1.0, dtype=work_dtype)
            c_lr = jnp.asarray(lr, dtype=work_dtype)
            c_eps = jnp.asarray(epsilon, dtype=work_dtype)
            step_f = next_step.astype(work_dtype)

            new_m = c_b1 * m + (c_one - c_b1) * g_arr
            new_v = c_b2 * v + (c_one - c_b2) * jnp.real(g_arr * jnp.conj(g_arr))
            m_hat = new_m / (c_one - c_b1**step_f)
            v_hat = new_v / (c_one - c_b2**step_f)
            upd = -c_lr * m_hat / (jnp.sqrt(v_hat) + c_eps)
            return upd, new_m, new_v

        leaves, treedef = jax.tree_util.tree_flatten(clipped)
        m_leaves, _ = jax.tree_util.tree_flatten(state.first_moment)
        v_leaves, _ = jax.tree_util.tree_flatten(state.second_moment)

        upd_leaves = []
        new_m_leaves = []
        new_v_leaves = []
        for g_l, m_l, v_l in zip(leaves, m_leaves, v_leaves, strict=True):
            u_l, nm_l, nv_l = _update_leaf(g_l, m_l, v_l)
            upd_leaves.append(u_l)
            new_m_leaves.append(nm_l)
            new_v_leaves.append(nv_l)

        updates = jax.tree_util.tree_unflatten(treedef, upd_leaves)
        if wd > 0.0 and params is not None:
            updates = jax.tree_util.tree_map(
                lambda u, p: (
                    u
                    - jnp.asarray(
                        lr * wd,
                        dtype=jnp.result_type(jnp.asarray(u).dtype, float),
                    )
                    * p
                ),
                updates,
                params,
            )
        next_m = jax.tree_util.tree_unflatten(treedef, new_m_leaves)
        next_v = jax.tree_util.tree_unflatten(treedef, new_v_leaves)
        return updates, AdamState(
            step=next_step, first_moment=next_m, second_moment=next_v
        )

    return Optimizer(init=init_fn, update=update_fn, name="adam")


def as_optimizer(optimizer: Optimizer | Any | None = None) -> Optimizer:
    """Return an :class:`Optimizer`, wrapping Optax-style transforms if given."""

    if optimizer is None:
        return adam()
    if isinstance(optimizer, Optimizer):
        return optimizer
    init_fn = getattr(optimizer, "init", None)
    update_fn = getattr(optimizer, "update", None)
    if callable(init_fn) and callable(update_fn):
        return Optimizer(
            init=init_fn,
            update=update_fn,
            name=type(optimizer).__name__,
        )
    msg = (
        "Expected an hp.train.Optimizer or Optax-compatible transformation with "
        f"init/update callables; got {type(optimizer).__name__}."
    )
    raise TypeError(msg)
