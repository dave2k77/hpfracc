"""Experimental training losses for differentiable FODE/FSDE workflows."""

from __future__ import annotations

from math import isfinite
from typing import Any

from hpfracc._backend import (
    get_jnp,
    is_tracer_conversion_error,
    validate_real_numeric_dtype,
)
from hpfracc.nn.fode import NeuralFODE, mse_loss
from hpfracc.nn.fsde import NeuralFSDE
from hpfracc.typing import PRNGKey, PyTree

_LOSS_CTX = "hpfracc.train losses"


def weighted_mse_loss(
    predicted: Any,
    target: Any,
    weights: Any | None = None,
) -> Any:
    """Mean-squared error with optional non-negative broadcastable weights."""

    if weights is None:
        return mse_loss(predicted, target)

    jnp = get_jnp(_LOSS_CTX)
    pred_arr = jnp.asarray(predicted)
    target_arr = jnp.asarray(target)
    if pred_arr.shape != target_arr.shape:
        msg = (
            "Expected predicted and target arrays to have matching shapes; "
            f"got {pred_arr.shape} and {target_arr.shape}."
        )
        raise ValueError(msg)

    weight_arr = jnp.asarray(weights)
    validate_real_numeric_dtype(
        weight_arr.dtype, message="Expected real numeric weights for weighted_mse_loss."
    )
    try:
        broadcast_weights = jnp.broadcast_to(weight_arr, pred_arr.shape)
    except ValueError as exc:
        msg = (
            f"Expected weights shape {weight_arr.shape} to be broadcastable to "
            f"{pred_arr.shape}."
        )
        raise ValueError(msg) from exc

    import numpy as np

    try:
        concrete_w = np.asarray(broadcast_weights, dtype=float)
    except (TypeError, ValueError) as exc:
        if not is_tracer_conversion_error(exc):
            raise ValueError("Expected finite non-negative weights.") from exc
    else:
        if not np.all(np.isfinite(concrete_w)) or np.any(concrete_w < 0.0):
            raise ValueError("Expected finite non-negative weights.")

    out_dtype = jnp.result_type(pred_arr.real.dtype, broadcast_weights.dtype, float)
    w_typed = jnp.asarray(broadcast_weights, dtype=out_dtype)
    residual = pred_arr - target_arr
    sq_err = jnp.real(residual * jnp.conj(residual)).astype(out_dtype)
    denom = jnp.sum(w_typed)
    zero = jnp.asarray(0.0, dtype=out_dtype)
    one = jnp.asarray(1.0, dtype=out_dtype)
    safe_denom = jnp.where(denom > zero, denom, one)
    return jnp.where(denom > zero, jnp.sum(w_typed * sq_err) / safe_denom, zero)


def trajectory_loss(
    model: NeuralFODE,
    *,
    ts: PyTree,
    initial_state: PyTree,
    params: PyTree,
    target: PyTree,
    weights: Any | None = None,
    rng_key: PRNGKey | None = None,
    inputs: PyTree | None = None,
) -> Any:
    """Compute (optionally weighted) trajectory MSE on a deterministic model."""

    result = model(
        ts=ts,
        initial_state=initial_state,
        params=params,
        rng_key=rng_key,
        inputs=inputs,
    )
    if (
        result.solver_info is not None
        and result.solver_info.diagnostics.get("grid") == "adaptive"
    ):
        raise ValueError(
            "trajectory_loss does not support padded adaptive-solver outputs "
            "directly; mask with solver_info.diagnostics['valid_mask'] or "
            "interpolate onto the target grid first."
        )
    predicted = result.observed if result.observed is not None else result.latent_state
    return weighted_mse_loss(predicted, target, weights=weights)


def ensemble_moment_loss(
    model: NeuralFSDE,
    *,
    ts: PyTree,
    initial_state: PyTree,
    params: PyTree,
    target_mean: PyTree,
    target_var: PyTree | None = None,
    rng_key: PRNGKey,
    n_trajectories: int,
    var_weight: float = 1.0,
    inputs: PyTree | None = None,
) -> Any:
    """Match empirical ensemble mean (and optional variance) of ``NeuralFSDE``."""

    if isinstance(var_weight, bool) or not isinstance(var_weight, (int, float)):
        raise ValueError(
            f"Expected non-negative finite var_weight, got {var_weight!r}."
        )
    vw = float(var_weight)
    if not isfinite(vw) or vw < 0.0:
        raise ValueError(
            f"Expected non-negative finite var_weight, got {var_weight!r}."
        )

    jnp = get_jnp(_LOSS_CTX)
    result = model.ensemble(
        ts=ts,
        initial_state=initial_state,
        params=params,
        rng_key=rng_key,
        n_trajectories=n_trajectories,
        inputs=inputs,
    )
    samples = result.observed if result.observed is not None else result.latent_state
    emp_mean = jnp.mean(samples, axis=1)
    loss = mse_loss(emp_mean, target_mean)
    if target_var is not None:
        emp_var = jnp.var(samples, axis=1)
        loss = loss + jnp.asarray(vw, dtype=loss.dtype) * mse_loss(emp_var, target_var)
    return loss
