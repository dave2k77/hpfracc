"""Experimental linear forward observation models for latent trajectories."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_real_numeric_dtype
from hpfracc.brain._guardrails import _resolve_float_dtype
from hpfracc.prob._pytree import _validate_finite_float, _validate_positive_int
from hpfracc.typing import PRNGKey, PyTree

_EEG_CTX = "hpfracc.observe.eeg"


def _infer_2d_shape(obj: Any) -> tuple[int, int]:
    shape = getattr(obj, "shape", None)
    if shape is not None:
        if len(shape) != 2 or int(shape[0]) < 1 or int(shape[1]) < 1:
            msg = f"Expected non-empty 2-D lead-field matrix; got shape {shape}."
            raise ValueError(msg)
        return int(shape[0]), int(shape[1])
    if isinstance(obj, (list, tuple)) and obj:
        row0 = obj[0]
        if isinstance(row0, (list, tuple)) and row0:
            n_cols = len(row0)
            if all(isinstance(r, (list, tuple)) and len(r) == n_cols for r in obj):
                return len(obj), n_cols
    raise ValueError("Expected non-empty 2-D lead-field matrix.")


@dataclass(frozen=True, slots=True)
class LinearLeadField:
    """Linear spatial sensor projection ``node_signal @ matrix.T``."""

    matrix: Any
    source_weights: Any | None = None
    channel_names: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        n_ch, _ = _infer_2d_shape(self.matrix)
        if self.channel_names is not None:
            if len(self.channel_names) != n_ch:
                msg = (
                    f"Expected {n_ch} channel_names matching lead-field rows; "
                    f"got {len(self.channel_names)}."
                )
                raise ValueError(msg)
        if self.source_weights is not None:
            sw_shape = getattr(self.source_weights, "shape", None)
            if sw_shape is not None:
                if len(sw_shape) != 1 or int(sw_shape[0]) < 1:
                    raise ValueError(
                        "Expected non-empty 1-D source_weights matching state_dim."
                    )
            elif isinstance(self.source_weights, (list, tuple)):
                if not self.source_weights:
                    raise ValueError("Expected non-empty 1-D source_weights.")
            else:
                raise ValueError("Expected 1-D sequence or array for source_weights.")

    @property
    def n_channels(self) -> int:
        """Number of projected observation channels."""

        return _infer_2d_shape(self.matrix)[0]

    @property
    def n_nodes(self) -> int:
        """Number of expected latent source nodes."""

        return _infer_2d_shape(self.matrix)[1]

    @classmethod
    def synthetic(
        cls,
        n_channels: int,
        n_nodes: int,
        *,
        rng_key: PRNGKey | None = None,
        spatial_scale: float = 0.35,
        zero_mean_reference: bool = True,
        dtype: Any = None,
    ) -> LinearLeadField:
        """Build a synthetic smooth unit-circle distance lead-field proxy."""

        channels = _validate_positive_int(n_channels, name="n_channels")
        nodes = _validate_positive_int(n_nodes, name="n_nodes")
        sigma = _validate_finite_float(
            spatial_scale, name="spatial_scale", positive=True
        )
        if not isinstance(zero_mean_reference, bool):
            raise TypeError(
                f"Expected boolean zero_mean_reference, got {zero_mean_reference!r}."
            )

        jax, jnp = get_jax(_EEG_CTX), get_jnp(_EEG_CTX)
        work_dtype = _resolve_float_dtype(
            dtype, jnp=jnp, msg="Expected real numeric lead-field dtype."
        )
        node_angles = jnp.linspace(
            0.0, 2.0 * math.pi, nodes, endpoint=False, dtype=work_dtype
        )
        chan_angles = (
            jnp.linspace(0.0, 2.0 * math.pi, channels, endpoint=False, dtype=work_dtype)
            + math.pi / nodes
        )
        node_xy = jnp.stack([jnp.cos(node_angles), jnp.sin(node_angles)], axis=-1)
        chan_xy = jnp.stack([jnp.cos(chan_angles), jnp.sin(chan_angles)], axis=-1)
        diff = chan_xy[:, None, :] - node_xy[None, :, :]
        dist_sq = jnp.sum(diff * diff, axis=-1)
        denom = jnp.asarray(2.0 * sigma * sigma, dtype=work_dtype)
        kernel = jnp.exp(-dist_sq / denom)

        if rng_key is not None:
            jitter = jnp.asarray(0.05, dtype=work_dtype) * jax.random.normal(
                rng_key, kernel.shape, dtype=work_dtype
            )
            kernel = kernel * jnp.exp(jitter)

        row_sums = jnp.sum(kernel, axis=1, keepdims=True)
        safe_sums = jnp.maximum(row_sums, jnp.asarray(1e-12, dtype=work_dtype))
        mat = kernel / safe_sums
        if zero_mean_reference and channels > 1:
            mat = mat - jnp.mean(mat, axis=0, keepdims=True)

        names = tuple(f"ch_{idx:02d}" for idx in range(channels))
        return cls(matrix=mat, channel_names=names)

    def __call__(self, latent_state: PyTree) -> Any:
        """Project ``(..., n_nodes[, state_dim])`` latent trajectories to channels."""

        jnp = get_jnp(_EEG_CTX)
        mat = jnp.asarray(self.matrix)
        validate_real_numeric_dtype(
            mat.dtype, message="Expected real numeric lead-field matrix."
        )
        if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
            raise ValueError(
                f"Expected non-empty 2-D lead-field matrix; got shape {mat.shape}."
            )
        state_arr = jnp.asarray(latent_state)
        validate_real_numeric_dtype(
            state_arr.dtype, message="Expected real numeric latent_state."
        )

        work_dtype = jnp.result_type(state_arr.dtype, float)
        if hasattr(self.matrix, "dtype") and not getattr(
            self.matrix, "weak_type", False
        ):
            work_dtype = jnp.result_type(work_dtype, mat.dtype)
        if self.source_weights is not None:
            sw = jnp.asarray(self.source_weights)
            validate_real_numeric_dtype(
                sw.dtype, message="Expected real numeric source_weights."
            )
            if sw.ndim != 1 or sw.shape[0] < 1:
                raise ValueError("Expected non-empty 1-D source_weights.")
            if hasattr(self.source_weights, "dtype") and not getattr(
                self.source_weights, "weak_type", False
            ):
                work_dtype = jnp.result_type(work_dtype, sw.dtype)
            sw_typed = jnp.asarray(sw, dtype=work_dtype)
        else:
            sw_typed = None

        mat_typed = jnp.asarray(mat, dtype=work_dtype)
        state_typed = jnp.asarray(state_arr, dtype=work_dtype)
        n_nodes = int(mat_typed.shape[1])

        if sw_typed is not None:
            if (
                state_typed.ndim < 2
                or state_typed.shape[-2] != n_nodes
                or state_typed.shape[-1] != sw_typed.shape[0]
            ):
                msg = (
                    f"Expected latent_state shape "
                    f"(..., {n_nodes}, {sw_typed.shape[0]}); "
                    f"got {state_typed.shape}."
                )
                raise ValueError(msg)
            node_signal = jnp.matmul(state_typed, sw_typed, precision="highest")
        elif (
            state_typed.ndim >= 2
            and state_typed.shape[-2] == n_nodes
            and state_typed.shape[-1] in (1, 2)
        ):
            node_signal = state_typed[..., 0]
        elif state_typed.ndim >= 1 and state_typed.shape[-1] == n_nodes:
            node_signal = state_typed
        else:
            msg = (
                f"Cannot match latent_state shape {state_typed.shape} to lead-field "
                f"n_nodes={n_nodes}; supply explicit source_weights for state_dim > 2."
            )
            raise ValueError(msg)

        return jnp.matmul(node_signal, mat_typed.T, precision="highest")
