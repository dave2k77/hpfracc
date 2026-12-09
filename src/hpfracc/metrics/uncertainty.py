"""Experimental predictive interval and calibration summary metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from hpfracc._backend import get_jnp, validate_real_numeric_dtype
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import Provenance, current_provenance
from hpfracc.prob._pytree import _validate_finite_float
from hpfracc.typing import PyTree

_UNC_CTX = "hpfracc.metrics.uncertainty"


@dataclass(frozen=True, slots=True)
class UncertaintySummaryResult:
    """Coverage, sharpness, error, and Winkler interval diagnostics."""

    empirical_coverage: float
    nominal_coverage: float | None
    calibration_error: float | None
    mean_interval_width: float
    sharpness: float
    winkler_score: float | None
    rmse: float
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of uncertainty metrics and provenance."""

        return {
            "empirical_coverage": float(self.empirical_coverage),
            "nominal_coverage": self.nominal_coverage,
            "calibration_error": self.calibration_error,
            "mean_interval_width": float(self.mean_interval_width),
            "sharpness": float(self.sharpness),
            "winkler_score": self.winkler_score,
            "rmse": float(self.rmse),
            "disclaimer": self.disclaimer,
            "metadata": self.metadata.to_dict(),
        }


def uncertainty_summary(
    mean: PyTree,
    lower: PyTree,
    upper: PyTree,
    observations: PyTree,
    *,
    nominal_coverage: float | None = None,
) -> UncertaintySummaryResult:
    """Summarize empirical interval calibration, width, RMSE, and Winkler score."""

    nom = (
        _validate_finite_float(
            nominal_coverage, name="nominal_coverage", unit_open=True
        )
        if nominal_coverage is not None
        else None
    )

    jnp = get_jnp(_UNC_CTX)
    mean_arr = jnp.asarray(mean)
    lower_arr = jnp.asarray(lower)
    upper_arr = jnp.asarray(upper)
    obs_arr = jnp.asarray(observations)
    for arr, name in (
        (mean_arr, "mean"),
        (lower_arr, "lower"),
        (upper_arr, "upper"),
        (obs_arr, "observations"),
    ):
        validate_real_numeric_dtype(
            arr.dtype, message=f"Expected real numeric {name} array."
        )
    if not (mean_arr.shape == lower_arr.shape == upper_arr.shape == obs_arr.shape):
        msg = (
            "Expected matching shapes for mean, lower, upper, and observations; "
            f"got {mean_arr.shape}, {lower_arr.shape}, {upper_arr.shape}, "
            f"{obs_arr.shape}."
        )
        raise ValueError(msg)
    if obs_arr.size == 0:
        raise ValueError("Expected non-empty observation arrays.")

    work_dtype = jnp.result_type(
        mean_arr.dtype, lower_arr.dtype, upper_arr.dtype, obs_arr.dtype, float
    )
    m = jnp.asarray(mean_arr, dtype=work_dtype)
    lo = jnp.asarray(lower_arr, dtype=work_dtype)
    hi = jnp.asarray(upper_arr, dtype=work_dtype)
    obs = jnp.asarray(obs_arr, dtype=work_dtype)

    widths = hi - lo
    covered = (obs >= lo) & (obs <= hi)
    emp_cov = float(jnp.mean(covered.astype(work_dtype)))
    mean_width = float(jnp.mean(widths))
    rmse = float(jnp.sqrt(jnp.mean((m - obs) ** 2)))

    if nom is not None:
        alpha = 1.0 - nom
        cal_err: float | None = emp_cov - nom
        penalty = (2.0 / alpha) * (
            jnp.maximum(lo - obs, jnp.asarray(0.0, dtype=work_dtype))
            + jnp.maximum(obs - hi, jnp.asarray(0.0, dtype=work_dtype))
        )
        winkler: float | None = float(jnp.mean(widths + penalty))
    else:
        cal_err = None
        winkler = None

    return UncertaintySummaryResult(
        empirical_coverage=emp_cov,
        nominal_coverage=nom,
        calibration_error=cal_err,
        mean_interval_width=mean_width,
        sharpness=mean_width,
        winkler_score=winkler,
        rmse=rmse,
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=current_provenance(
            config={
                "metric": "uncertainty_summary",
                "nominal_coverage": nom,
                "dtype": str(work_dtype),
            }
        ),
    )
