"""Experimental fractional Wilson-Cowan neural-mass node model."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_real_numeric_dtype
from hpfracc.brain._guardrails import _resolve_float_dtype
from hpfracc.brain.connectomes import Connectome
from hpfracc.prob._pytree import _validate_finite_float
from hpfracc.typing import ArrayLike, PRNGKey, PyTree

_NODE_CTX = "hpfracc.brain.node_models"
_PARAM_FIELDS = (
    "c_ee",
    "c_ei",
    "c_ie",
    "c_ii",
    "tau_e",
    "tau_i",
    "a_e",
    "a_i",
    "theta_e",
    "theta_i",
    "r_e",
    "r_i",
    "p_ext",
    "q_ext",
)


def _infer_work_dtype(state_arr: Any, params: Any, adj_raw: Any, *, jnp: Any) -> Any:
    dtype_candidates: list[Any] = [jnp.result_type(state_arr.dtype, float)]
    if adj_raw is not None:
        dt = getattr(adj_raw, "dtype", None)
        if dt is not None and not getattr(adj_raw, "weak_type", False):
            dtype_candidates.append(jnp.result_type(dt, float))
    if isinstance(params, Mapping):
        for key in ("g", *_PARAM_FIELDS):
            val = params.get(key)
            dt = getattr(val, "dtype", None)
            if dt is not None and not getattr(val, "weak_type", False):
                dtype_candidates.append(jnp.result_type(dt, float))
    work_dtype = dtype_candidates[0]
    for dt in dtype_candidates[1:]:
        work_dtype = jnp.result_type(work_dtype, dt)
    return work_dtype


@dataclass(frozen=True, slots=True)
class FractionalWilsonCowan:
    """Coupled excitatory-inhibitory Wilson-Cowan node dynamics for Caputo FDEs.

    Connectivity weights ``W`` follow row-target, column-source convention so
    coupled excitatory input is ``(W @ E)_i = sum_j W_{ij} E_j``.
    """

    connectivity: ArrayLike | Connectome | None = None
    tau_e: float = 1.0
    tau_i: float = 2.0
    c_ee: float = 12.0
    c_ei: float = 4.0
    c_ie: float = 13.0
    c_ii: float = 11.0
    a_e: float = 1.2
    a_i: float = 1.0
    theta_e: float = 2.8
    theta_i: float = 4.0
    r_e: float = 0.0
    r_i: float = 0.0
    coupling_strength: float = 1.0
    p_ext: float = 1.25
    q_ext: float = 0.0

    def __post_init__(self) -> None:
        for name in ("tau_e", "tau_i", "a_e", "a_i"):
            _validate_finite_float(getattr(self, name), name=name, positive=True)
        for name in ("r_e", "r_i"):
            _validate_finite_float(getattr(self, name), name=name, nonnegative=True)
        for name in (
            "c_ee",
            "c_ei",
            "c_ie",
            "c_ii",
            "theta_e",
            "theta_i",
            "coupling_strength",
            "p_ext",
            "q_ext",
        ):
            _validate_finite_float(getattr(self, name), name=name)

    def default_params(self, *, dtype: Any = None) -> dict[str, Any]:
        """Return trainable parameter dictionary initialized from model defaults."""

        jnp = get_jnp(_NODE_CTX)
        work_dtype = _resolve_float_dtype(
            dtype, jnp=jnp, msg="Expected real numeric parameter dtype."
        )
        out = {"g": jnp.asarray(self.coupling_strength, dtype=work_dtype)}
        for name in _PARAM_FIELDS:
            out[name] = jnp.asarray(getattr(self, name), dtype=work_dtype)
        return out

    def _resolve_scalar(
        self,
        params: Mapping[str, Any] | None,
        key: str,
        fallback: float,
        *,
        jnp: Any,
        work_dtype: Any,
    ) -> Any:
        if params is not None and key in params and params[key] is not None:
            return jnp.asarray(params[key], dtype=work_dtype)
        return jnp.asarray(fallback, dtype=work_dtype)

    def __call__(
        self,
        t: ArrayLike,
        state: PyTree,
        params: PyTree | None,
        *,
        rng_key: PRNGKey | None = None,
        inputs: PyTree | None = None,
    ) -> Any:
        """Evaluate Wilson-Cowan derivatives ``(dE, dI)`` with shape ``(..., n, 2)``."""

        del t, rng_key
        jax, jnp = get_jax(_NODE_CTX), get_jnp(_NODE_CTX)
        state_arr = jnp.asarray(state)
        validate_real_numeric_dtype(
            state_arr.dtype,
            message="Expected real numeric state for FractionalWilsonCowan.",
        )
        if state_arr.ndim < 2 or state_arr.shape[-1] != 2 or state_arr.shape[-2] < 1:
            msg = (
                "Expected state shape (..., n_nodes, 2) with n_nodes >= 1; "
                f"got {state_arr.shape}."
            )
            raise ValueError(msg)

        params_map = params if isinstance(params, Mapping) else {}
        raw_conn = (
            params_map["connectivity"]
            if "connectivity" in params_map and params_map["connectivity"] is not None
            else self.connectivity
        )
        adj_raw = raw_conn.adjacency if isinstance(raw_conn, Connectome) else raw_conn
        work_dtype = _infer_work_dtype(state_arr, params_map, adj_raw, jnp=jnp)
        state_typed = jnp.asarray(state_arr, dtype=work_dtype)

        n_nodes = int(state_typed.shape[-2])
        e_pop = state_typed[..., 0]
        i_pop = state_typed[..., 1]

        if adj_raw is not None:
            adj = jnp.asarray(adj_raw, dtype=work_dtype)
            validate_real_numeric_dtype(
                adj.dtype, message="Expected real numeric connectivity matrix."
            )
            if adj.ndim != 2 or adj.shape != (n_nodes, n_nodes):
                msg = (
                    f"Expected connectivity matrix shape ({n_nodes}, {n_nodes}); "
                    f"got {adj.shape}."
                )
                raise ValueError(msg)
            coupled_e = jnp.matmul(e_pop, adj.T, precision="highest")
        else:
            coupled_e = jnp.zeros_like(e_pop)

        if inputs is None:
            p_in = jnp.asarray(0.0, dtype=work_dtype)
            q_in = jnp.asarray(0.0, dtype=work_dtype)
        else:
            in_arr = jnp.asarray(inputs, dtype=work_dtype)
            if in_arr.shape == state_typed.shape:
                p_in = in_arr[..., 0]
                q_in = in_arr[..., 1]
            elif in_arr.shape == e_pop.shape or in_arr.ndim == 0:
                p_in = in_arr
                q_in = jnp.asarray(0.0, dtype=work_dtype)
            else:
                msg = (
                    f"Expected inputs of shape {state_typed.shape}, {e_pop.shape}, "
                    f"or scalar; got {in_arr.shape}."
                )
                raise ValueError(msg)

        g = self._resolve_scalar(
            params_map, "g", self.coupling_strength, jnp=jnp, work_dtype=work_dtype
        )
        p_vals = {
            name: self._resolve_scalar(
                params_map,
                name,
                getattr(self, name),
                jnp=jnp,
                work_dtype=work_dtype,
            )
            for name in _PARAM_FIELDS
        }

        one = jnp.asarray(1.0, dtype=work_dtype)
        drive_e = (
            p_vals["c_ee"] * e_pop
            - p_vals["c_ei"] * i_pop
            + g * coupled_e
            + p_vals["p_ext"]
            + p_in
            - p_vals["theta_e"]
        )
        drive_i = (
            p_vals["c_ie"] * e_pop
            - p_vals["c_ii"] * i_pop
            + p_vals["q_ext"]
            + q_in
            - p_vals["theta_i"]
        )
        sig_e = jax.nn.sigmoid(p_vals["a_e"] * drive_e)
        sig_i = jax.nn.sigmoid(p_vals["a_i"] * drive_i)
        d_e = (-e_pop + (one - p_vals["r_e"] * e_pop) * sig_e) / p_vals["tau_e"]
        d_i = (-i_pop + (one - p_vals["r_i"] * i_pop) * sig_i) / p_vals["tau_i"]
        return jnp.stack([d_e, d_i], axis=-1)

    def jacobian(self, state: PyTree, params: PyTree | None = None) -> Any:
        """Compute the exact ``(2*n_nodes, 2*n_nodes)`` state-space Jacobian."""

        jax, jnp = get_jax(_NODE_CTX), get_jnp(_NODE_CTX)
        state_arr = jnp.asarray(state)
        validate_real_numeric_dtype(
            state_arr.dtype, message="Expected real numeric state for jacobian."
        )
        if state_arr.ndim != 2 or state_arr.shape[1] != 2 or state_arr.shape[0] < 1:
            msg = (
                f"Expected 2-D state (n_nodes, 2) for jacobian; got {state_arr.shape}."
            )
            raise ValueError(msg)
        work_dtype = _infer_work_dtype(
            state_arr,
            params if isinstance(params, Mapping) else {},
            None,
            jnp=jnp,
        )
        state_typed = jnp.asarray(state_arr, dtype=work_dtype)
        zero_t = jnp.asarray(0.0, dtype=work_dtype)
        shape = state_typed.shape
        return jax.jacfwd(
            lambda flat: self(zero_t, flat.reshape(shape), params).reshape((-1,))
        )(state_typed.reshape((-1,)))
