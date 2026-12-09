"""Shared estimate container and statistical helpers for hp.metrics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_real_numeric_dtype
from hpfracc.prob._pytree import _export_pytree, _validate_positive_int
from hpfracc.typing import PRNGKey

_METRIC_CTX = "hpfracc.metrics"


@dataclass(frozen=True, slots=True)
class MetricEstimate:
    """Point and optional interval estimate returned by metric estimators."""

    name: str
    point: float | None
    lower: float | None
    upper: float | None
    interval_mass: float | None
    interval_method: str
    valid: bool
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of the metric estimate."""

        return {
            "name": self.name,
            "point": _export_pytree(self.point),
            "lower": _export_pytree(self.lower),
            "upper": _export_pytree(self.upper),
            "interval_mass": _export_pytree(self.interval_mass),
            "interval_method": self.interval_method,
            "valid": bool(self.valid),
            "warnings": list(self.warnings),
            "diagnostics": _export_pytree(self.diagnostics),
        }


def _as_2d_signal(signals: Any, *, ctx: str) -> tuple[Any, tuple[int, ...], Any]:
    """Convert real numeric signals to ``(n_time, n_channels)`` preserving float32."""

    jnp = get_jnp(ctx)
    arr = jnp.asarray(signals)
    validate_real_numeric_dtype(
        arr.dtype, message=f"Expected real numeric signals in {ctx}."
    )
    if arr.ndim < 1 or arr.shape[0] < 1 or arr.size == 0:
        msg = f"Expected non-empty signals with leading time axis in {ctx}."
        raise ValueError(msg)
    work_dtype = jnp.result_type(arr.dtype, float)
    typed = jnp.asarray(arr, dtype=work_dtype)
    trail_shape = typed.shape[1:]
    mat = typed[:, None] if typed.ndim == 1 else typed.reshape((typed.shape[0], -1))
    return mat, trail_shape, work_dtype


def _z_crit(interval_mass: float) -> float:
    from jax.scipy.special import ndtri

    jnp = get_jnp(_METRIC_CTX)
    prob = 0.5 * (1.0 + interval_mass)
    return float(ndtri(jnp.asarray(prob)))


def _ols_slope_and_se(
    x: Any, y: Any
) -> tuple[float, float, float | None, float | None]:
    """Compute 1-D OLS slope, intercept, standard error of slope, and R^2."""

    import numpy as np

    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = int(xv.shape[0])
    if n < 3 or yv.shape[0] != n:
        return float("nan"), float("nan"), None, None
    if not (np.all(np.isfinite(xv)) and np.all(np.isfinite(yv))):
        return float("nan"), float("nan"), None, None

    xm = float(np.mean(xv))
    ym = float(np.mean(yv))
    dx = xv - xm
    dy = yv - ym
    ss_x = float(np.sum(dx * dx))
    if not isfinite(ss_x) or ss_x <= 0.0:
        return float("nan"), float("nan"), None, None

    slope = float(np.sum(dx * dy) / ss_x)
    intercept = ym - slope * xm
    resid = yv - (intercept + slope * xv)
    sse = float(np.sum(resid * resid))
    s2 = max(sse, 0.0) / float(n - 2)
    se_slope = float(np.sqrt(s2 / ss_x))
    ss_y = float(np.sum(dy * dy))
    r2 = 1.0 - (sse / ss_y) if ss_y > 0.0 else (1.0 if sse == 0.0 else 0.0)
    return slope, intercept, se_slope, float(r2)


def _summarize_estimates(
    values_1d: Sequence[float] | Any,
    *,
    interval_mass: float,
    rng_key: PRNGKey | None,
    n_bootstrap: int,
    fallback_se: float | None = None,
    fallback_method: str = "ols_se",
) -> tuple[float | None, float | None, float | None, str, tuple[str, ...]]:
    """Aggregate channel/sample estimates into point and confidence interval bounds."""

    import numpy as np

    vals = np.asarray(list(values_1d), dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return (
            None,
            None,
            None,
            "none",
            ("No finite per-channel estimates available.",),
        )

    point = float(np.mean(finite))
    if finite.size >= 2:
        if rng_key is not None:
            boot_n = _validate_positive_int(n_bootstrap, name="n_bootstrap")
            jax, jnp = get_jax(_METRIC_CTX), get_jnp(_METRIC_CTX)
            sample_arr = jnp.asarray(finite)
            idx = jax.random.randint(
                rng_key, (boot_n, int(finite.size)), 0, int(finite.size)
            )
            boot_means = jnp.mean(sample_arr[idx], axis=1)
            alpha_tail = 0.5 * (1.0 - interval_mass)
            lower = float(jnp.quantile(boot_means, alpha_tail))
            upper = float(jnp.quantile(boot_means, 1.0 - alpha_tail))
            return point, lower, upper, "bootstrap", ()

        se = float(np.std(finite, ddof=1) / np.sqrt(float(finite.size)))
        if se == 0.0:
            return point, point, point, "normal_se", ()
        z = _z_crit(interval_mass)
        return point, point - z * se, point + z * se, "normal_se", ()

    if fallback_se is not None and isfinite(fallback_se) and fallback_se >= 0.0:
        z = _z_crit(interval_mass)
        half_width = z * float(fallback_se)
        return point, point - half_width, point + half_width, fallback_method, ()

    return (
        point,
        None,
        None,
        "none",
        ("Single finite estimate without a valid standard error; interval omitted.",),
    )
