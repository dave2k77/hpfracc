"""Experimental criticality-inspired summary metrics and structured report."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_positive_dt
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import Provenance, current_provenance
from hpfracc.metrics._common import (
    MetricEstimate,
    _as_2d_signal,
    _ols_slope_and_se,
    _summarize_estimates,
)
from hpfracc.metrics.spectral import psd_slope
from hpfracc.prob._pytree import (
    _export_pytree,
    _validate_finite_float,
    _validate_positive_int,
)
from hpfracc.typing import PRNGKey, PyTree

_CRIT_CTX = "hpfracc.metrics.criticality"
_VALID_METRICS = ("psd_slope", "dfa", "avalanche", "branching_ratio")
_VALID_POLARITIES = ("abs", "positive")
_VALID_BRANCHING_MODES = ("ols", "ratio")


@dataclass(frozen=True, slots=True)
class CriticalityReport:
    """Structured multi-metric report separating point and interval estimates."""

    point_estimates: dict[str, float | None]
    interval_estimates: dict[str, tuple[float | None, float | None]]
    estimates: dict[str, MetricEstimate]
    metrics: tuple[str, ...]
    interval_mass: float
    dt: float
    warnings: tuple[str, ...] = ()
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export separating point/interval estimates."""

        return {
            "point_estimates": _export_pytree(self.point_estimates),
            "interval_estimates": {
                k: list(_export_pytree(v)) for k, v in self.interval_estimates.items()
            },
            "estimates": {k: v.to_dict() for k, v in self.estimates.items()},
            "metrics": list(self.metrics),
            "interval_mass": float(self.interval_mass),
            "dt": float(self.dt),
            "warnings": list(self.warnings),
            "disclaimer": self.disclaimer,
            "metadata": self.metadata.to_dict(),
        }


def dfa_exponent(
    signals: PyTree,
    *,
    min_scale: int = 4,
    max_scale: int | None = None,
    n_scales: int = 12,
    interval_mass: float = 0.95,
    rng_key: PRNGKey | None = None,
    n_bootstrap: int = 200,
) -> MetricEstimate:
    """Estimate Detrended Fluctuation Analysis (DFA-1) scaling exponent."""

    min_s = _validate_positive_int(min_scale, name="min_scale")
    scales_req = _validate_positive_int(n_scales, name="n_scales")
    mass = _validate_finite_float(interval_mass, name="interval_mass", unit_open=True)
    if min_s < 3:
        raise ValueError(f"Expected min_scale >= 3 for linear detrending; got {min_s}.")

    import numpy as np

    jnp = get_jnp(_CRIT_CTX)
    mat, _, work_dtype = _as_2d_signal(signals, ctx=_CRIT_CTX)
    n_time, n_channels = int(mat.shape[0]), int(mat.shape[1])

    max_s = (
        n_time // 4
        if max_scale is None
        else _validate_positive_int(max_scale, name="max_scale")
    )
    if n_time < 16 or max_s <= min_s:
        return MetricEstimate(
            name="dfa",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=(
                f"Expected n_time >= 16 and max_scale > min_scale for DFA; "
                f"got n_time={n_time}, min_scale={min_s}, max_scale={max_s}.",
            ),
            diagnostics={"n_time": n_time, "n_scales": 0},
        )

    raw_scales = np.geomspace(min_s, min(max_s, n_time // 2), num=scales_req)
    scale_list = sorted(
        {int(round(s)) for s in raw_scales if min_s <= int(round(s)) <= n_time // 2}
    )
    if len(scale_list) < 3:
        return MetricEstimate(
            name="dfa",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=(
                f"Expected at least 3 distinct DFA scales; got {len(scale_list)}.",
            ),
            diagnostics={"n_time": n_time, "scales": scale_list},
        )

    profile = jnp.cumsum(mat - jnp.mean(mat, axis=0, keepdims=True), axis=0)
    fluct_rows: list[np.ndarray] = []
    for s in scale_list:
        n_win = n_time // s
        trimmed = profile[: n_win * s].reshape((n_win, s, n_channels))
        t_idx = jnp.arange(s, dtype=work_dtype) - jnp.asarray(
            0.5 * (s - 1), dtype=work_dtype
        )
        t_var = jnp.asarray(float(s * (s * s - 1)) / 12.0, dtype=work_dtype)
        w_mean = jnp.mean(trimmed, axis=1, keepdims=True)
        w_slope = jnp.sum(trimmed * t_idx[None, :, None], axis=1, keepdims=True) / t_var
        trend = w_mean + w_slope * t_idx[None, :, None]
        resid = trimmed - trend
        rms_s = jnp.sqrt(jnp.mean(resid * resid, axis=(0, 1)))
        fluct_rows.append(np.asarray(rms_s, dtype=np.float64))

    fluct_mat = np.stack(fluct_rows, axis=0)
    scales_np = np.asarray(scale_list, dtype=np.float64)

    exponents: list[float] = []
    ses: list[float | None] = []
    r2s: list[float] = []
    for ch in range(n_channels):
        ch_f = fluct_mat[:, ch]
        pos = np.isfinite(ch_f) & (ch_f > 0.0)
        if int(np.sum(pos)) < 3:
            exponents.append(float("nan"))
            ses.append(None)
            r2s.append(float("nan"))
            continue
        slope, _, se_val, r2 = _ols_slope_and_se(
            np.log10(scales_np[pos]), np.log10(ch_f[pos])
        )
        exponents.append(slope)
        ses.append(se_val)
        r2s.append(float("nan") if r2 is None else float(r2))

    valid_ses = [s for s in ses if s is not None]
    fallback_se = valid_ses[0] if len(valid_ses) == 1 else None
    point, lower, upper, method, warn = _summarize_estimates(
        exponents,
        interval_mass=mass,
        rng_key=rng_key,
        n_bootstrap=n_bootstrap,
        fallback_se=fallback_se,
        fallback_method="ols_se",
    )
    valid = point is not None
    finite_r2 = [v for v in r2s if np.isfinite(v)]
    return MetricEstimate(
        name="dfa",
        point=point,
        lower=lower,
        upper=upper,
        interval_mass=mass,
        interval_method=method,
        valid=valid,
        warnings=warn
        if valid
        else (*warn, "DFA fluctuations collapsed across all channels."),
        diagnostics={
            "scales": scale_list,
            "r_squared": float(np.mean(finite_r2)) if finite_r2 else None,
            "per_channel": _export_pytree(exponents),
        },
    )


def avalanche_metrics(
    signals: PyTree,
    *,
    threshold_sd: float = 1.5,
    polarity: str = "abs",
    min_avalanches: int = 10,
    interval_mass: float = 0.95,
    rng_key: PRNGKey | None = None,
    n_bootstrap: int = 200,
) -> MetricEstimate:
    """Compute threshold-excursion avalanche size exponent via discrete Clauset MLE."""

    thresh = _validate_finite_float(threshold_sd, name="threshold_sd", positive=True)
    if polarity not in _VALID_POLARITIES:
        raise ValueError(
            f"Unknown polarity {polarity!r}; expected {_VALID_POLARITIES}."
        )
    min_av = _validate_positive_int(min_avalanches, name="min_avalanches")
    mass = _validate_finite_float(interval_mass, name="interval_mass", unit_open=True)

    import numpy as np

    mat, _, _ = _as_2d_signal(signals, ctx=_CRIT_CTX)
    x_np = np.asarray(mat, dtype=np.float64)
    n_time, _ = x_np.shape
    means = np.mean(x_np, axis=0, keepdims=True)
    stds = np.std(x_np, axis=0, keepdims=True)
    if float(np.max(stds)) <= 0.0:
        return MetricEstimate(
            name="avalanche",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=("Signal has zero temporal variance; cannot extract avalanches.",),
            diagnostics={
                "n_avalanches": 0,
                "mean_size": None,
                "mean_duration": None,
                "silent_fraction": 1.0,
            },
        )

    safe_stds = np.where(stds > 0.0, stds, 1.0)
    z = np.where(stds > 0.0, (x_np - means) / safe_stds, 0.0)
    active = (np.abs(z) > thresh) if polarity == "abs" else (z > thresh)
    bin_counts = np.sum(active, axis=1)

    sizes: list[int] = []
    durations: list[int] = []
    cur_size = 0
    cur_dur = 0
    for count in bin_counts:
        val = int(count)
        if val > 0:
            cur_size += val
            cur_dur += 1
        elif cur_dur > 0:
            sizes.append(cur_size)
            durations.append(cur_dur)
            cur_size = 0
            cur_dur = 0
    if cur_dur > 0:
        sizes.append(cur_size)
        durations.append(cur_dur)

    silent_fraction = float(np.mean(bin_counts == 0))
    n_aval = len(sizes)
    mean_size = float(np.mean(sizes)) if sizes else None
    mean_dur = float(np.mean(durations)) if durations else None
    diag = {
        "n_avalanches": n_aval,
        "mean_size": mean_size,
        "mean_duration": mean_dur,
        "silent_fraction": silent_fraction,
        "threshold_sd": thresh,
        "polarity": polarity,
    }

    if n_aval < min_av:
        return MetricEstimate(
            name="avalanche",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=(
                f"Detected only {n_aval} avalanche(s) (< min_avalanches={min_av}); "
                "power-law size exponent unavailable.",
            ),
            diagnostics=diag,
        )

    sizes_np = np.asarray(sizes, dtype=np.float64)
    log_sum = float(np.sum(np.log(sizes_np / 0.5)))
    if not math.isfinite(log_sum) or log_sum <= 0.0:
        return MetricEstimate(
            name="avalanche",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=("Non-positive log-size sum in avalanche MLE.",),
            diagnostics=diag,
        )

    tau = 1.0 + float(n_aval) / log_sum
    se_tau = (tau - 1.0) / math.sqrt(float(n_aval))

    if rng_key is not None:
        boot_n = _validate_positive_int(n_bootstrap, name="n_bootstrap")
        jax, jnp = get_jax(_CRIT_CTX), get_jnp(_CRIT_CTX)
        log_vals = jnp.log(jnp.asarray(sizes_np) / 0.5)
        idx = jax.random.randint(rng_key, (boot_n, n_aval), 0, n_aval)
        boot_taus = 1.0 + float(n_aval) / jnp.sum(log_vals[idx], axis=1)
        alpha_tail = 0.5 * (1.0 - mass)
        lower = float(jnp.quantile(boot_taus, alpha_tail))
        upper = float(jnp.quantile(boot_taus, 1.0 - alpha_tail))
        method = "bootstrap"
    else:
        from jax.scipy.special import ndtri

        jnp = get_jnp(_CRIT_CTX)
        z_crit = float(ndtri(jnp.asarray(0.5 * (1.0 + mass))))
        lower = tau - z_crit * se_tau
        upper = tau + z_crit * se_tau
        method = "asymptotic_se"

    return MetricEstimate(
        name="avalanche",
        point=tau,
        lower=lower,
        upper=upper,
        interval_mass=mass,
        interval_method=method,
        valid=True,
        warnings=(),
        diagnostics=diag,
    )


def branching_ratio(
    signals: PyTree,
    *,
    mode: str = "ols",
    threshold_sd: float = 1.5,
    interval_mass: float = 0.95,
    rng_key: PRNGKey | None = None,
    n_bootstrap: int = 200,
) -> MetricEstimate:
    """Estimate lag-1 branching ratio using centered OLS or active-bin ratios."""

    if mode not in _VALID_BRANCHING_MODES:
        raise ValueError(
            f"Unknown branching mode {mode!r}; expected {_VALID_BRANCHING_MODES}."
        )
    thresh = _validate_finite_float(threshold_sd, name="threshold_sd", positive=True)
    mass = _validate_finite_float(interval_mass, name="interval_mass", unit_open=True)

    import numpy as np

    mat, _, _ = _as_2d_signal(signals, ctx=_CRIT_CTX)
    x_np = np.asarray(mat, dtype=np.float64)
    n_time, n_channels = x_np.shape
    if n_time < 4:
        return MetricEstimate(
            name="branching_ratio",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=(
                f"Expected n_time >= 4 for branching_ratio; got n_time={n_time}.",
            ),
            diagnostics={"mode": mode, "n_time": n_time},
        )

    if mode == "ols":
        slopes: list[float] = []
        ses: list[float | None] = []
        for ch in range(n_channels):
            a0 = x_np[:-1, ch]
            a1 = x_np[1:, ch]
            slope, _, se_val, _ = _ols_slope_and_se(a0, a1)
            slopes.append(slope)
            ses.append(se_val)

        fallback_se: float | None = None
        fallback_method = "ols_se"
        if n_channels == 1 and math.isfinite(slopes[0]):
            n_pairs = n_time - 1
            if n_pairs >= 16:
                k_blocks = min(8, max(2, n_pairs // 16))
                block_slopes = []
                for blk in np.array_split(x_np, k_blocks, axis=0):
                    if blk.shape[0] >= 4:
                        b_slope, _, _, _ = _ols_slope_and_se(blk[:-1, 0], blk[1:, 0])
                        if math.isfinite(b_slope):
                            block_slopes.append(b_slope)
                if len(block_slopes) >= 2:
                    b_se = float(
                        np.std(block_slopes, ddof=1) / math.sqrt(len(block_slopes))
                    )
                    if b_se > 0.0:
                        fallback_se = b_se
                        fallback_method = "block_se"
            if fallback_se is None:
                fallback_se = ses[0]

        point, lower, upper, method, warn = _summarize_estimates(
            slopes,
            interval_mass=mass,
            rng_key=rng_key,
            n_bootstrap=n_bootstrap,
            fallback_se=fallback_se,
            fallback_method=fallback_method,
        )
        valid = point is not None
        return MetricEstimate(
            name="branching_ratio",
            point=point,
            lower=lower,
            upper=upper,
            interval_mass=mass,
            interval_method=method,
            valid=valid,
            warnings=warn
            if valid
            else (*warn, "Signal has zero lag-1 variance across all channels."),
            diagnostics={"mode": mode, "per_channel": _export_pytree(slopes)},
        )

    # Classic active-bin ratio mode on z-scored network excursion counts
    means = np.mean(x_np, axis=0, keepdims=True)
    stds = np.std(x_np, axis=0, keepdims=True)
    if float(np.max(stds)) <= 0.0:
        return MetricEstimate(
            name="branching_ratio",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=("Zero variance signal in active-bin branching ratio.",),
            diagnostics={"mode": mode, "n_active_pairs": 0},
        )
    safe_stds = np.where(stds > 0.0, stds, 1.0)
    z = np.where(stds > 0.0, (x_np - means) / safe_stds, 0.0)
    active_counts = np.sum(z > thresh, axis=1).astype(np.float64)
    active_mask = active_counts[:-1] > 0.0
    if not np.any(active_mask):
        return MetricEstimate(
            name="branching_ratio",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=("No active parent bins detected for ratio branching estimate.",),
            diagnostics={"mode": mode, "n_active_pairs": 0},
        )
    ratios = active_counts[1:][active_mask] / active_counts[:-1][active_mask]
    point, lower, upper, method, warn = _summarize_estimates(
        ratios,
        interval_mass=mass,
        rng_key=rng_key,
        n_bootstrap=n_bootstrap,
        fallback_se=None,
    )
    return MetricEstimate(
        name="branching_ratio",
        point=point,
        lower=lower,
        upper=upper,
        interval_mass=mass,
        interval_method=method,
        valid=point is not None,
        warnings=warn,
        diagnostics={"mode": mode, "n_active_pairs": int(ratios.shape[0])},
    )


def _extract_signals_and_ts(eeg: Any) -> tuple[Any, Any]:
    from hpfracc.brain.phantom import PhantomSimulationResult
    from hpfracc.observe.runner import ObservationResult

    if isinstance(eeg, ObservationResult):
        return eeg.signals, eeg.ts
    if isinstance(eeg, PhantomSimulationResult):
        if eeg.observation is not None:
            return eeg.observation.signals, (
                eeg.observation.ts
                if eeg.observation.ts is not None
                else eeg.simulation.ts
            )
        return eeg.simulation.latent_state, eeg.simulation.ts
    return eeg, None


def _infer_dt_from_ts(ts: Any) -> float | None:
    if ts is None:
        return None
    import numpy as np

    arr = np.asarray(ts, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 2 or not np.all(np.isfinite(arr)):
        return None
    diffs = np.diff(arr)
    if not np.all(diffs > 0.0):
        return None
    return float(diffs[0])


def report(
    eeg: Any,
    *,
    dt: float | None = None,
    metrics: Sequence[str] = ("psd_slope", "dfa", "avalanche", "branching_ratio"),
    rng_key: PRNGKey | None = None,
    interval_mass: float = 0.95,
    n_bootstrap: int = 200,
    fmin: float | None = None,
    fmax: float | None = None,
    avalanche_threshold: float = 1.5,
    min_avalanches: int = 10,
    branching_mode: str = "ols",
) -> CriticalityReport:
    """Compute a criticality summary separating point and interval estimates."""

    metric_names = tuple(metrics)
    if not metric_names:
        raise ValueError("Expected non-empty metrics sequence.")
    for name in metric_names:
        if name not in _VALID_METRICS:
            msg = (
                f"Unknown criticality metric {name!r}; "
                f"expected one of {_VALID_METRICS}."
            )
            raise ValueError(msg)
    mass = _validate_finite_float(interval_mass, name="interval_mass", unit_open=True)
    if dt is not None:
        validate_positive_dt(dt)

    signals, inferred_ts = _extract_signals_and_ts(eeg)
    warnings_list: list[str] = []
    if dt is not None:
        dt_val = float(dt)
    else:
        dt_from_ts = _infer_dt_from_ts(inferred_ts)
        if dt_from_ts is not None:
            dt_val = dt_from_ts
        else:
            dt_val = 1.0
            warnings_list.append(
                "No dt or time grid supplied; defaulted dt=1.0 sample^-1 "
                "for spectral frequencies."
            )

    if rng_key is not None:
        jax = get_jax(_CRIT_CTX)
        keys = jax.random.split(rng_key, len(metric_names))
    else:
        keys = [None] * len(metric_names)

    estimates: dict[str, MetricEstimate] = {}
    points: dict[str, float | None] = {}
    intervals: dict[str, tuple[float | None, float | None]] = {}

    for name, m_key in zip(metric_names, keys, strict=True):
        if name == "psd_slope":
            est = psd_slope(
                signals,
                dt=dt_val,
                fmin=fmin,
                fmax=fmax,
                interval_mass=mass,
                rng_key=m_key,
                n_bootstrap=n_bootstrap,
            )
        elif name == "dfa":
            est = dfa_exponent(
                signals,
                interval_mass=mass,
                rng_key=m_key,
                n_bootstrap=n_bootstrap,
            )
        elif name == "avalanche":
            est = avalanche_metrics(
                signals,
                threshold_sd=avalanche_threshold,
                min_avalanches=min_avalanches,
                interval_mass=mass,
                rng_key=m_key,
                n_bootstrap=n_bootstrap,
            )
        else:
            est = branching_ratio(
                signals,
                mode=branching_mode,
                threshold_sd=avalanche_threshold,
                interval_mass=mass,
                rng_key=m_key,
                n_bootstrap=n_bootstrap,
            )

        estimates[name] = est
        points[name] = est.point
        intervals[name] = (est.lower, est.upper)
        for msg in est.warnings:
            warnings_list.append(f"[{name}] {msg}")

    return CriticalityReport(
        point_estimates=points,
        interval_estimates=intervals,
        estimates=estimates,
        metrics=metric_names,
        interval_mass=mass,
        dt=dt_val,
        warnings=tuple(warnings_list),
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=current_provenance(
            config={
                "component": "hp.metrics.criticality.report",
                "metrics": list(metric_names),
                "dt": dt_val,
                "interval_mass": mass,
                "branching_mode": branching_mode,
            }
        ),
    )
