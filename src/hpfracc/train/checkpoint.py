"""Pickle-free ``.npz`` + JSON pytree checkpointing with provenance."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hpfracc._backend import get_jnp
from hpfracc.config import Provenance, RuntimeTarget, current_provenance
from hpfracc.train.optimizers import AdamState, SGDState
from hpfracc.typing import PyTree

_CKPT_CTX = "hpfracc.train checkpointing"
_MANIFEST_KEY = "__hpfracc_manifest__"


@dataclass(frozen=True, slots=True)
class CheckpointMetadata:
    """Metadata attached to a saved training checkpoint."""

    step: int
    loss: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of the checkpoint metadata."""

        return {
            "step": int(self.step),
            "loss": None if self.loss is None else float(self.loss),
            "metrics": {str(k): float(v) for k, v in self.metrics.items()},
            "provenance": self.provenance.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CheckpointData:
    """Loaded parameters, optional optimizer state, and metadata."""

    params: PyTree
    opt_state: PyTree | None
    metadata: CheckpointMetadata


def _encode_node(
    value: Any,
    arrays: dict[str, Any],
) -> Any:
    import numpy as np

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, SGDState):
        return {
            "__hpfracc_type__": "SGDState",
            "fields": [
                _encode_node(value.step, arrays),
                _encode_node(value.velocity, arrays),
            ],
        }
    if isinstance(value, AdamState):
        return {
            "__hpfracc_type__": "AdamState",
            "fields": [
                _encode_node(value.step, arrays),
                _encode_node(value.first_moment, arrays),
                _encode_node(value.second_moment, arrays),
            ],
        }
    if isinstance(value, tuple):
        return {
            "__hpfracc_type__": "tuple",
            "items": [_encode_node(item, arrays) for item in value],
        }
    if isinstance(value, list):
        return [_encode_node(item, arrays) for item in value]
    if isinstance(value, dict):
        encoded_items = []
        for k, v in value.items():
            if not isinstance(k, str):
                msg = (
                    "Checkpoint dictionaries require string keys without pickle; "
                    f"got key of type {type(k).__name__}."
                )
                raise TypeError(msg)
            encoded_items.append([k, _encode_node(v, arrays)])
        return {"__hpfracc_type__": "dict", "items": encoded_items}
    if isinstance(value, np.generic) or hasattr(value, "__array__"):
        arr = np.asarray(value)
        if arr.dtype == np.dtype(object):
            raise TypeError("Checkpoint arrays with dtype=object are not supported.")
        leaf_name = f"leaf_{len(arrays)}"
        arrays[leaf_name] = arr
        return {"__hpfracc_leaf__": leaf_name}
    msg = (
        "Checkpoint serialization avoids pickle and only supports nested "
        "dict/list/tuple/None/primitive values, SGDState/AdamState, and numeric "
        f"arrays; got {type(value).__name__}."
    )
    raise TypeError(msg)


def _decode_node(node: Any, npz_data: Any, jnp: Any) -> Any:
    if node is None or isinstance(node, (bool, int, float, str)):
        return node
    if isinstance(node, list):
        return [_decode_node(item, npz_data, jnp) for item in node]
    if isinstance(node, dict):
        if "__hpfracc_leaf__" in node:
            return jnp.asarray(npz_data[node["__hpfracc_leaf__"]])
        node_type = node.get("__hpfracc_type__")
        if node_type == "dict":
            return {k: _decode_node(v, npz_data, jnp) for k, v in node["items"]}
        if node_type == "tuple":
            return tuple(_decode_node(item, npz_data, jnp) for item in node["items"])
        if node_type == "SGDState":
            fields = [_decode_node(f, npz_data, jnp) for f in node["fields"]]
            return SGDState(*fields)
        if node_type == "AdamState":
            fields = [_decode_node(f, npz_data, jnp) for f in node["fields"]]
            return AdamState(*fields)
        return {k: _decode_node(v, npz_data, jnp) for k, v in node.items()}
    raise ValueError(f"Corrupt checkpoint manifest node: {node!r}.")


def save_checkpoint(
    path: str | Path,
    params: PyTree,
    *,
    opt_state: PyTree | None = None,
    step: int = 0,
    loss: float | None = None,
    metrics: dict[str, float] | None = None,
    provenance: Provenance | None = None,
) -> Path:
    """Save parameters, optional optimizer state, and provenance without pickle."""

    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    prov = provenance if provenance is not None else current_provenance()
    meta = CheckpointMetadata(
        step=int(step),
        loss=None if loss is None else float(loss),
        metrics={}
        if metrics is None
        else {str(k): float(v) for k, v in metrics.items()},
        provenance=prov,
    )
    arrays: dict[str, Any] = {}
    manifest = {
        "format_version": 1,
        "params": _encode_node(params, arrays),
        "opt_state": _encode_node(opt_state, arrays),
        "metadata": meta.to_dict(),
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    arrays[_MANIFEST_KEY] = np.frombuffer(manifest_bytes, dtype=np.uint8)
    with target.open("wb") as handle:
        np.savez(handle, **arrays)
    return target


def load_checkpoint(path: str | Path) -> CheckpointData:
    """Load a pickle-free ``.npz`` checkpoint back into JAX arrays."""

    import numpy as np

    target = Path(path)
    jnp = get_jnp(_CKPT_CTX)
    with np.load(target, allow_pickle=False) as zf:
        if _MANIFEST_KEY not in zf:
            raise ValueError(f"Missing HPFRACC checkpoint manifest in {target}.")
        raw_manifest = bytes(zf[_MANIFEST_KEY].tolist()).decode("utf-8")
        manifest = json.loads(raw_manifest)
        params = _decode_node(manifest["params"], zf, jnp)
        opt_state = _decode_node(manifest["opt_state"], zf, jnp)
        raw_meta = manifest["metadata"]
        raw_prov = raw_meta["provenance"]
        prov = Provenance(
            package_version=raw_prov["package_version"],
            commit_hash=raw_prov.get("commit_hash"),
            backend=raw_prov.get("backend", "jax"),
            runtime_target=RuntimeTarget(raw_prov.get("runtime_target", "cpu")),
            timestamp_utc=raw_prov.get("timestamp_utc"),
            config=dict(raw_prov.get("config", {})),
        )
        metadata = CheckpointMetadata(
            step=int(raw_meta["step"]),
            loss=raw_meta.get("loss"),
            metrics=dict(raw_meta.get("metrics", {})),
            provenance=prov,
        )
    return CheckpointData(params=params, opt_state=opt_state, metadata=metadata)
