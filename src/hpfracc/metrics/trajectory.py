"""Experimental trajectory summary metrics along leading time axes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hpfracc._backend import get_jnp, validate_positive_dt, validate_real_numeric_dtype
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import Provenance, current_provenance
from hpfracc.prob._pytree import _export_pytree
from hpfracc.typing import PyTree

_TRAJ_CTX = "hpfracc.metrics.trajectory"


@dataclass(frozen=True, slots=True)
class TrajectorySummaryResult:
    """Summary statistics along the leading time axis of a trajectory array."""

    mean: Any
    std: Any
    rms: Any
    min_val: Any
    max_val: Any
    peak_to_peak: Any
    energy: Any
    n_time: int
    dt: float | None
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export with non-clinical provenance metadata."""

        return {
            "mean": _export_pytree(self.mean),
            "std": _export_pytree(self.std),
            "rms": _export_pytree(self.rms),
            "min_val": _export_pytree(self.min_val),
            "max_val": _export_pytree(self.max_val),
            "peak_to_peak": _export_pytree(self.peak_to_peak),
            "energy": _export_pytree(self.energy),
            "n_time": int(self.n_time),
            "dt": None if self.dt is None else float(self.dt),
            "disclaimer": self.disclaimer,
            "metadata": self.metadata.to_dict(),
        }


def trajectory_summary(
    trajectory: PyTree,
    *,
    dt: float | None = None,
) -> TrajectorySummaryResult:
    """Compute time-axis mean, std, RMS, extrema, peak-to-peak, and L2 energy."""

    if dt is not None:
        validate_positive_dt(dt)
    jnp = get_jnp(_TRAJ_CTX)
    arr = jnp.asarray(trajectory)
    validate_real_numeric_dtype(
        arr.dtype, message="Expected real numeric trajectory array."
    )
    if arr.ndim < 1 or arr.shape[0] < 1 or arr.size == 0:
        raise ValueError("Expected non-empty trajectory with leading time axis.")
    work_dtype = jnp.result_type(arr.dtype, float)
    x = jnp.asarray(arr, dtype=work_dtype)
    scale = jnp.asarray(1.0 if dt is None else float(dt), dtype=work_dtype)

    mean = jnp.mean(x, axis=0)
    std = jnp.std(x, axis=0)
    sq_mean = jnp.mean(x * x, axis=0)
    rms = jnp.sqrt(sq_mean)
    min_val = jnp.min(x, axis=0)
    max_val = jnp.max(x, axis=0)
    peak_to_peak = max_val - min_val
    energy = jnp.sum(x * x, axis=0) * scale

    return TrajectorySummaryResult(
        mean=mean,
        std=std,
        rms=rms,
        min_val=min_val,
        max_val=max_val,
        peak_to_peak=peak_to_peak,
        energy=energy,
        n_time=int(x.shape[0]),
        dt=None if dt is None else float(dt),
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=current_provenance(
            config={
                "metric": "trajectory_summary",
                "n_time": int(x.shape[0]),
                "dt": None if dt is None else float(dt),
                "dtype": str(work_dtype),
            }
        ),
    )
