"""Lightweight probabilistic calibration utilities."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from math import isfinite, pi
from typing import Any

from hpfracc._backend import (
    get_jax,
    get_jnp,
    is_tracer_conversion_error,
    validate_real_numeric_dtype,
)
from hpfracc.config import Provenance
from hpfracc.nn import NeuralFODE
from hpfracc.typing import PyTree

_PROB_CTX = "hpfracc.prob calibration utilities"


def _export_value(value: Any) -> Any:
    import numpy as np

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
    return arr.tolist()


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Grid-calibration result for a scalar parameter."""

    parameter_name: str
    parameter_grid: PyTree
    log_likelihoods: PyTree
    posterior_weights: PyTree
    best_index: int
    best_params: dict[str, Any]
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of the calibration result."""

        payload = asdict(self)
        payload["parameter_grid"] = _export_value(self.parameter_grid)
        payload["log_likelihoods"] = _export_value(self.log_likelihoods)
        payload["posterior_weights"] = _export_value(self.posterior_weights)
        payload["best_index"] = int(self.best_index)
        payload["best_params"] = {
            key: _export_value(val) for key, val in self.best_params.items()
        }
        payload["metadata"] = self.metadata.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class PosteriorPredictiveResult:
    """Posterior predictive trajectories and summary statistics."""

    trajectories: PyTree
    mean: PyTree
    lower: PyTree
    upper: PyTree
    weights: PyTree
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of the posterior predictive summary."""

        payload = asdict(self)
        payload["trajectories"] = _export_value(self.trajectories)
        payload["mean"] = _export_value(self.mean)
        payload["lower"] = _export_value(self.lower)
        payload["upper"] = _export_value(self.upper)
        payload["weights"] = _export_value(self.weights)
        payload["metadata"] = self.metadata.to_dict()
        return payload


def _validate_positive_scalar(value: Any, *, name: str) -> float | None:
    """Validate a finite positive scalar, returning None if traced under JAX."""

    msg = f"Expected positive {name}, got {value}."
    if value is None or isinstance(value, (bool, complex, str, bytes)):
        raise ValueError(msg)
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        validate_real_numeric_dtype(dtype, message=msg)
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return None
        raise ValueError(msg) from exc
    if not isfinite(scalar) or not scalar > 0.0:
        raise ValueError(msg)
    return scalar


def _validate_weights(
    weights: Any, *, expected_len: int | None = None, allow_traced: bool = True
) -> None:
    """Validate 1-D finite non-negative weights with strictly positive sum."""

    msg = "Expected non-empty 1-D finite non-negative weights with positive sum."
    if weights is None or isinstance(weights, (bool, complex, str, bytes)):
        raise ValueError(msg)
    dtype = getattr(weights, "dtype", None)
    if dtype is not None:
        validate_real_numeric_dtype(dtype, message=msg)
    ndim = getattr(weights, "ndim", None)
    shape = getattr(weights, "shape", None)
    if ndim is not None and ndim != 1:
        raise ValueError(msg)
    if shape is not None and (
        len(shape) != 1 or shape[0] < 1
        or (expected_len is not None and shape[0] != expected_len)
    ):
        raise ValueError(msg)

    import numpy as np

    try:
        concrete = np.asarray(weights)
    except (TypeError, ValueError) as exc:
        if allow_traced and is_tracer_conversion_error(exc):
            return
        raise ValueError(msg) from exc

    validate_real_numeric_dtype(concrete.dtype, message=msg)
    if concrete.ndim != 1 or concrete.shape[0] < 1:
        raise ValueError(msg)
    if expected_len is not None and concrete.shape[0] != expected_len:
        raise ValueError(msg)
    concrete_f = concrete.astype(np.float64)
    if not np.all(np.isfinite(concrete_f)) or np.any(concrete_f < 0.0):
        raise ValueError(msg)
    if not float(np.sum(concrete_f)) > 0.0:
        raise ValueError(msg)


def gaussian_log_likelihood(
    predicted: PyTree,
    observed: PyTree,
    *,
    noise_scale: float,
) -> Any:
    """Compute an independent Gaussian log likelihood."""

    _validate_positive_scalar(noise_scale, name="noise_scale")

    jnp = get_jnp(_PROB_CTX)
    pred_arr = jnp.asarray(predicted)
    obs_arr = jnp.asarray(observed)
    if pred_arr.shape != obs_arr.shape:
        msg = (
            "Expected predicted and observed arrays to have matching shapes; "
            f"got {pred_arr.shape} and {obs_arr.shape}."
        )
        raise ValueError(msg)

    residual = obs_arr - pred_arr
    calc_dtype = jnp.result_type(residual.real.dtype, noise_scale, float)
    sigma = jnp.asarray(noise_scale, dtype=calc_dtype)
    variance = sigma**2
    return -0.5 * jnp.sum((residual**2) / variance + jnp.log(2.0 * pi * variance))


def normalize_log_weights(log_weights: PyTree) -> Any:
    """Normalize log weights with a numerically stable softmax."""

    jax = get_jax(_PROB_CTX)
    return jax.nn.softmax(get_jnp(_PROB_CTX).asarray(log_weights))


def weighted_quantile(values: PyTree, weights: PyTree, q: float) -> Any:
    """Quantile of a discrete weighted distribution along the leading axis.

    ``values`` has the weighted (grid/sample) axis first, shape ``(n, ...)``;
    ``weights`` is a length-``n`` non-negative vector (it is renormalized here).

    This uses the right-continuous inverse empirical CDF: the ``q``-quantile is
    the smallest value whose cumulative weight, in ascending value order, is at
    least ``q``.
    """

    q_msg = f"Expected quantile level q in [0, 1], got {q}."
    if q is None or isinstance(q, (bool, complex, str, bytes)):
        raise ValueError(q_msg)
    q_dtype = getattr(q, "dtype", None)
    if q_dtype is not None:
        validate_real_numeric_dtype(q_dtype, message=q_msg)
    try:
        q_val = float(q)
    except (TypeError, ValueError) as exc:
        raise ValueError(q_msg) from exc
    if not isfinite(q_val) or not 0.0 <= q_val <= 1.0:
        raise ValueError(q_msg)

    jnp = get_jnp(_PROB_CTX)
    values_arr = jnp.asarray(values)
    if values_arr.ndim < 1 or values_arr.shape[0] < 1:
        raise ValueError("Expected non-empty values with weighted axis first.")
    weights_arr = jnp.asarray(weights)
    _validate_weights(
        weights_arr, expected_len=values_arr.shape[0], allow_traced=True
    )

    weight_dtype = jnp.result_type(weights_arr.real.dtype, float)
    weights_f = jnp.asarray(weights_arr, dtype=weight_dtype)
    total = jnp.sum(weights_f)
    valid_total = (
        jnp.isfinite(total)
        & (total > 0)
        & jnp.all(jnp.isfinite(weights_f) & (weights_f >= 0))
    )
    normalized = weights_f / jnp.where(valid_total, total, 1.0)

    order = jnp.argsort(values_arr, axis=0)
    sorted_values = jnp.take_along_axis(values_arr, order, axis=0)
    weight_shape = (values_arr.shape[0],) + (1,) * (values_arr.ndim - 1)
    broadcast_weights = jnp.broadcast_to(
        normalized.reshape(weight_shape), values_arr.shape
    )
    sorted_weights = jnp.take_along_axis(broadcast_weights, order, axis=0)

    cumulative = jnp.cumsum(sorted_weights, axis=0)
    last_cum = cumulative[-1:]
    cumulative = cumulative / jnp.where(last_cum > 0, last_cum, 1.0)
    # Match tolerance to working-precision roundoff and guarantee attainment at q=1.
    tol = jnp.asarray(
        1e-12 if jnp.finfo(weight_dtype).bits > 32 else 1e-6,
        dtype=weight_dtype,
    )
    at_or_above = cumulative >= (jnp.asarray(q_val, dtype=weight_dtype) - tol)
    at_or_above = at_or_above.at[-1].set(True)
    index = jnp.argmax(at_or_above, axis=0)
    quantile = jnp.take_along_axis(sorted_values, index[None, ...], axis=0)[0]
    out_dtype = jnp.result_type(values_arr, weight_dtype)
    return jnp.where(
        valid_total,
        quantile.astype(out_dtype),
        jnp.asarray(float("nan"), dtype=out_dtype),
    )


def grid_calibrate_scalar(
    model: NeuralFODE,
    *,
    ts: PyTree,
    initial_state: PyTree,
    observations: PyTree,
    parameter_name: str,
    parameter_grid: PyTree,
    fixed_params: dict[str, Any] | None = None,
    noise_scale: float = 0.05,
) -> CalibrationResult:
    """Evaluate a scalar parameter grid under a Gaussian observation model."""

    _validate_positive_scalar(noise_scale, name="noise_scale")
    jax, jnp = get_jax(_PROB_CTX), get_jnp(_PROB_CTX)
    fixed = {} if fixed_params is None else dict(fixed_params)
    grid = jnp.asarray(parameter_grid)
    if grid.ndim != 1 or grid.shape[0] < 1:
        msg = "Expected non-empty 1-D parameter_grid for scalar calibration."
        raise ValueError(msg)

    def evaluate_point(value: Any) -> Any:
        params = {**fixed, parameter_name: value}
        result = model(ts=ts, initial_state=initial_state, params=params)
        predicted = (
            result.observed if result.observed is not None else result.latent_state
        )
        return gaussian_log_likelihood(
            predicted,
            observations,
            noise_scale=noise_scale,
        )

    log_likelihood_array = jax.vmap(evaluate_point)(grid)
    weights = normalize_log_weights(log_likelihood_array)
    best_index = int(jnp.argmax(log_likelihood_array))
    best_params = {**fixed, parameter_name: grid[best_index]}
    return CalibrationResult(
        parameter_name=parameter_name,
        parameter_grid=grid,
        log_likelihoods=log_likelihood_array,
        posterior_weights=weights,
        best_index=best_index,
        best_params=best_params,
    )


def posterior_predictive(
    model: NeuralFODE,
    *,
    ts: PyTree,
    initial_state: PyTree,
    parameter_name: str,
    parameter_grid: PyTree,
    weights: PyTree,
    fixed_params: dict[str, Any] | None = None,
    interval_mass: float = 0.9,
) -> PosteriorPredictiveResult:
    """Generate weighted posterior predictive trajectories from a scalar grid."""

    if not 0.0 < float(interval_mass) < 1.0:
        msg = f"Expected interval_mass in (0, 1), got {interval_mass}."
        raise ValueError(msg)

    jax, jnp = get_jax(_PROB_CTX), get_jnp(_PROB_CTX)
    fixed = {} if fixed_params is None else dict(fixed_params)
    grid = jnp.asarray(parameter_grid)
    if grid.ndim != 1 or grid.shape[0] < 1:
        msg = "Expected non-empty 1-D parameter_grid for posterior predictive."
        raise ValueError(msg)
    weights_arr = jnp.asarray(weights)
    _validate_weights(weights_arr, expected_len=grid.shape[0], allow_traced=False)
    weight_dtype = jnp.result_type(weights_arr.real.dtype, float)
    weights_f = jnp.asarray(weights_arr, dtype=weight_dtype)
    normalized = weights_f / jnp.sum(weights_f)

    def evaluate_trajectory(value: Any) -> Any:
        params = {**fixed, parameter_name: value}
        result = model(ts=ts, initial_state=initial_state, params=params)
        return result.observed if result.observed is not None else result.latent_state

    stacked = jax.vmap(evaluate_trajectory)(grid)
    reshape = (normalized.shape[0],) + (1,) * (stacked.ndim - 1)
    mean = jnp.sum(stacked * normalized.reshape(reshape), axis=0)
    alpha = (1.0 - float(interval_mass)) / 2.0
    lower = weighted_quantile(stacked, normalized, alpha)
    upper = weighted_quantile(stacked, normalized, 1.0 - alpha)
    return PosteriorPredictiveResult(
        trajectories=stacked,
        mean=mean,
        lower=lower,
        upper=upper,
        weights=normalized,
    )
