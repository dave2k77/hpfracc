"""Experimental synthetic structural connectome generators."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER, _resolve_float_dtype
from hpfracc.config import Provenance, current_provenance
from hpfracc.prob._pytree import (
    _export_pytree,
    _validate_finite_float,
    _validate_positive_int,
)
from hpfracc.typing import PRNGKey

_CONN_CTX = "hpfracc.brain.connectomes"
_VALID_NORMALIZATIONS = ("spectral_radius", "row_sum", "none")


@dataclass(frozen=True, slots=True)
class Connectome:
    """Structured synthetic connectivity matrix and module partition metadata."""

    adjacency: Any
    module_ids: Any
    spectral_radius: float
    n_nodes: int
    n_modules: int
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export with non-clinical provenance metadata."""

        return {
            "adjacency": _export_pytree(self.adjacency),
            "module_ids": _export_pytree(self.module_ids),
            "spectral_radius": float(self.spectral_radius),
            "n_nodes": int(self.n_nodes),
            "n_modules": int(self.n_modules),
            "disclaimer": self.disclaimer,
            "diagnostics": _export_pytree(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


def _compute_spectral_radius(adj: Any, *, symmetric: bool, jnp: Any) -> float:
    if symmetric:
        evals = jnp.linalg.eigvalsh(adj)
        return float(jnp.max(jnp.abs(evals)))
    import numpy as np

    # Use host NumPy eigvals for general non-symmetric matrices (XLA:GPU eig
    # is unsupported on some CUDA targets).
    evals = np.linalg.eigvals(np.asarray(adj, dtype=np.float64))
    return float(np.max(np.abs(evals)))


def _validate_probability(value: Any, *, name: str) -> float:
    scalar = _validate_finite_float(value, name=name, nonnegative=True)
    if scalar > 1.0:
        raise ValueError(f"Expected {name} in [0, 1], got {value!r}.")
    return scalar


def random_modular(
    n_nodes: int,
    *,
    n_modules: int = 4,
    p_intra: float = 0.6,
    p_inter: float = 0.1,
    weight_intra: float = 1.0,
    weight_inter: float = 0.25,
    rng_key: PRNGKey,
    symmetric: bool = True,
    normalize: str = "spectral_radius",
    target_spectral_radius: float = 1.0,
    dtype: Any = None,
) -> Connectome:
    """Generate a synthetic modular connectome with balanced blocks."""

    nodes = _validate_positive_int(n_nodes, name="n_nodes")
    if nodes < 2:
        raise ValueError(f"Expected n_nodes >= 2, got {n_nodes!r}.")
    modules = _validate_positive_int(n_modules, name="n_modules")
    if modules > nodes:
        raise ValueError(f"Expected n_modules <= n_nodes ({nodes}); got {n_modules!r}.")
    p_in = _validate_probability(p_intra, name="p_intra")
    p_out = _validate_probability(p_inter, name="p_inter")
    w_in = _validate_finite_float(weight_intra, name="weight_intra", nonnegative=True)
    w_out = _validate_finite_float(weight_inter, name="weight_inter", nonnegative=True)
    if not isinstance(symmetric, bool):
        raise TypeError(f"Expected boolean symmetric flag, got {symmetric!r}.")
    if normalize not in _VALID_NORMALIZATIONS:
        msg = (
            f"Unknown normalize mode {normalize!r}; expected one of "
            f"{_VALID_NORMALIZATIONS}."
        )
        raise ValueError(msg)
    target_rho = _validate_finite_float(
        target_spectral_radius, name="target_spectral_radius", positive=True
    )
    jax, jnp = get_jax(_CONN_CTX), get_jnp(_CONN_CTX)
    work_dtype = _resolve_float_dtype(
        dtype, jnp=jnp, msg="Expected real numeric connectome dtype."
    )
    zero = jnp.asarray(0.0, dtype=work_dtype)
    one = jnp.asarray(1.0, dtype=work_dtype)

    module_ids = (jnp.arange(nodes, dtype=jnp.int32) * modules) // nodes
    same_mod = module_ids[:, None] == module_ids[None, :]
    prob_mat = jnp.where(
        same_mod,
        jnp.asarray(p_in, dtype=work_dtype),
        jnp.asarray(p_out, dtype=work_dtype),
    )
    weight_mat = jnp.where(
        same_mod,
        jnp.asarray(w_in, dtype=work_dtype),
        jnp.asarray(w_out, dtype=work_dtype),
    )

    draw = jax.random.uniform(rng_key, (nodes, nodes), dtype=work_dtype)
    adj = jnp.where(draw < prob_mat, weight_mat, zero)
    adj = jnp.where(jnp.eye(nodes, dtype=bool), zero, adj)
    if symmetric:
        upper = jnp.triu(adj, k=1)
        adj = upper + upper.T

    if normalize == "spectral_radius":
        rho_raw = _compute_spectral_radius(adj, symmetric=symmetric, jnp=jnp)
        if rho_raw > 0.0:
            adj = adj * jnp.asarray(target_rho / rho_raw, dtype=work_dtype)
    elif normalize == "row_sum":
        row_sums = jnp.sum(adj, axis=1, keepdims=True)
        safe_sums = jnp.where(row_sums > zero, row_sums, one)
        adj = jnp.where(row_sums > zero, adj / safe_sums, zero)

    spectral_radius = _compute_spectral_radius(adj, symmetric=symmetric, jnp=jnp)
    off_diag = ~jnp.eye(nodes, dtype=bool)
    nonzero_edges = (adj != zero) & off_diag
    intra_mask = same_mod & off_diag
    inter_mask = (~same_mod) & off_diag
    intra_possible = int(jnp.sum(intra_mask))
    inter_possible = int(jnp.sum(inter_mask))

    return Connectome(
        adjacency=adj,
        module_ids=module_ids,
        spectral_radius=spectral_radius,
        n_nodes=nodes,
        n_modules=modules,
        disclaimer=NON_CLINICAL_DISCLAIMER,
        diagnostics={
            "symmetric": symmetric,
            "normalize": normalize,
            "edge_count": int(jnp.sum(nonzero_edges)),
            "intra_density": (
                float(jnp.sum(nonzero_edges & intra_mask)) / intra_possible
                if intra_possible > 0
                else 0.0
            ),
            "inter_density": (
                float(jnp.sum(nonzero_edges & inter_mask)) / inter_possible
                if inter_possible > 0
                else 0.0
            ),
            "dtype": str(work_dtype),
        },
        metadata=current_provenance(
            config={
                "generator": "random_modular",
                "n_nodes": nodes,
                "n_modules": modules,
                "p_intra": p_in,
                "p_inter": p_out,
                "symmetric": symmetric,
                "normalize": normalize,
                "target_spectral_radius": target_rho,
            }
        ),
    )
