"""Experimental graph-coupled neural dynamics helpers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from numbers import Integral
from typing import Any

from hpfracc._backend import get_jnp, validate_real_numeric_dtype
from hpfracc.typing import ArrayLike, DynamicsFn, PRNGKey, PyTree

_GRAPH_CTX = "hpfracc.nn graph-coupled dynamics"
_VALID_MODES = ("raw", "diffusive", "normalized_laplacian")


def _apply_graph_operator(adj: Any, hidden_2d: Any, *, mode: str) -> Any:
    jnp = get_jnp(_GRAPH_CTX)
    if mode == "raw":
        return jnp.matmul(adj, hidden_2d, precision="highest")
    degrees = jnp.sum(adj, axis=1)
    if mode == "diffusive":
        return jnp.matmul(adj, hidden_2d, precision="highest") - (
            degrees[:, None] * hidden_2d
        )
    positive = degrees > 0
    one = jnp.asarray(1.0, dtype=hidden_2d.dtype)
    zero = jnp.asarray(0.0, dtype=hidden_2d.dtype)
    safe_deg = jnp.where(positive, degrees, one)
    inv_sqrt = jnp.where(positive, one / jnp.sqrt(safe_deg), zero)
    indicator = jnp.where(positive, one, zero)
    scaled = inv_sqrt[:, None] * hidden_2d
    convolved = inv_sqrt[:, None] * jnp.matmul(adj, scaled, precision="highest")
    return convolved - indicator[:, None] * hidden_2d


@dataclass(frozen=True, slots=True)
class GraphCoupledDynamics:
    """Combine nodewise local dynamics with `(n_nodes, n_nodes)` graph coupling.

    Computes ``local_dynamics(t, state, params) + strength * C(state)``, where:

    - ``mode="raw"`` uses ``W @ h``;
    - ``mode="diffusive"`` uses ``(W - D) @ h`` (attractive when ``strength > 0``);
    - ``mode="normalized_laplacian"`` uses ``(D^(-1/2) W D^(-1/2) - I) @ h``
      with safe zero-degree handling for isolated nodes.
    """

    local_dynamics: DynamicsFn
    connectivity: ArrayLike | None = None
    connectivity_param: str | None = None
    coupling_strength: float | None = 1.0
    coupling_param: str | None = None
    mode: str = "diffusive"
    node_axis: int = 0
    coupling_fn: Callable[[Any, PyTree], Any] | None = None

    def __post_init__(self) -> None:
        if self.mode not in _VALID_MODES:
            msg = (
                f"Unknown coupling mode {self.mode!r}; expected one of {_VALID_MODES}."
            )
            raise ValueError(msg)
        if (self.connectivity is None) == (self.connectivity_param is None):
            msg = "Provide exactly one of connectivity or connectivity_param."
            raise ValueError(msg)
        if isinstance(self.node_axis, bool) or not isinstance(self.node_axis, Integral):
            raise ValueError(f"Expected integer node_axis, got {self.node_axis!r}.")
        if self.coupling_param is None and self.coupling_strength is None:
            raise ValueError(
                "Provide coupling_strength when coupling_param is not set."
            )

    def __call__(
        self,
        t: ArrayLike,
        state: PyTree,
        params: PyTree,
        *,
        rng_key: PRNGKey | None = None,
        inputs: PyTree | None = None,
    ) -> Any:
        """Evaluate ``local_dynamics + coupling`` on a single time-slice state."""

        jnp = get_jnp(_GRAPH_CTX)
        raw_adj = (
            params[self.connectivity_param]
            if self.connectivity_param is not None
            else self.connectivity
        )
        adj = jnp.asarray(raw_adj)
        validate_real_numeric_dtype(
            adj.dtype, message="Expected real numeric connectivity matrix."
        )
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1] or adj.shape[0] < 1:
            msg = (
                "Expected square non-empty (n_nodes, n_nodes) connectivity; "
                f"got shape {adj.shape}."
            )
            raise ValueError(msg)

        state_arr = jnp.asarray(state)
        validate_real_numeric_dtype(
            state_arr.dtype, message="Expected real numeric graph state."
        )
        n_nodes = int(adj.shape[0])
        raw_axis = int(self.node_axis)
        axis = raw_axis if raw_axis >= 0 else state_arr.ndim + raw_axis
        if axis < 0 or axis >= state_arr.ndim:
            msg = (
                f"node_axis={raw_axis} out of range for state shape {state_arr.shape}."
            )
            raise ValueError(msg)
        if state_arr.shape[axis] != n_nodes:
            msg = (
                f"Expected state axis {axis} to match connectivity size {n_nodes}; "
                f"got state shape {state_arr.shape}."
            )
            raise ValueError(msg)

        work_dtype = jnp.result_type(state_arr.dtype, adj.dtype, float)
        local_raw = self.local_dynamics(
            t, state, params, rng_key=rng_key, inputs=inputs
        )
        local = jnp.asarray(local_raw, dtype=work_dtype)
        if local.shape != state_arr.shape:
            msg = (
                f"Expected local_dynamics output shape {state_arr.shape}; "
                f"got {local.shape}."
            )
            raise ValueError(msg)

        coupled_src = (
            self.coupling_fn(state_arr, params)
            if self.coupling_fn is not None
            else state_arr
        )
        coupled_arr = jnp.asarray(coupled_src, dtype=work_dtype)
        if coupled_arr.shape != state_arr.shape:
            msg = (
                f"Expected coupling_fn output shape {state_arr.shape}; "
                f"got {coupled_arr.shape}."
            )
            raise ValueError(msg)

        moved = jnp.moveaxis(coupled_arr, axis, 0)
        trailing = moved.shape[1:]
        n_features = prod(trailing) if trailing else 1
        if n_features == 0:
            return local
        hidden_2d = moved.reshape((n_nodes, n_features))
        adj_typed = jnp.asarray(adj, dtype=work_dtype)
        coupled_2d = _apply_graph_operator(adj_typed, hidden_2d, mode=self.mode)
        coupled_moved = coupled_2d.reshape(moved.shape)
        coupled = jnp.moveaxis(coupled_moved, 0, axis)

        raw_strength = (
            params[self.coupling_param]
            if self.coupling_param is not None
            else self.coupling_strength
        )
        strength = jnp.asarray(raw_strength, dtype=work_dtype)
        return local + strength * coupled
