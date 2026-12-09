"""Experimental Welch power spectral density and log-log slope metrics."""

from __future__ import annotations

import math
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
from hpfracc.prob._pytree import (
    _export_pytree,
    _validate_finite_float,
    _validate_positive_int,
)
from hpfracc.typing import PRNGKey, PyTree

_SPEC_CTX = "hpfracc.metrics.spectral"
_VALID_WINDOWS = ("hann", "boxcar")


@dataclass(frozen=True, slots=True)
class SpectralDensityResult:
    """One-sided Welch/periodogram PSD output with non-clinical metadata."""

    frequencies: Any
    psd: Any
    dt: float
    method: str
    n_segments: int
    segment_length: int
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of frequencies, PSD, and provenance."""

        return {
            "frequencies": _export_pytree(self.frequencies),
            "psd": _export_pytree(self.psd),
            "dt": float(self.dt),
            "method": self.method,
            "n_segments": int(self.n_segments),
            "segment_length": int(self.segment_length),
            "disclaimer": self.disclaimer,
            "metadata": self.metadata.to_dict(),
        }


def power_spectral_density(
    signals: PyTree,
    *,
    dt: float,
    n_per_seg: int | None = None,
    overlap: float = 0.5,
    window: str = "hann",
) -> SpectralDensityResult:
    """Estimate one-sided Parseval-normalized PSD via pure-JAX Welch averaging."""

    validate_positive_dt(dt)
    dt_val = float(dt)
    ov = _validate_finite_float(overlap, name="overlap", nonnegative=True)
    if ov >= 1.0:
        raise ValueError(f"Expected overlap in [0, 1), got {overlap!r}.")
    if window not in _VALID_WINDOWS:
        raise ValueError(f"Unknown window {window!r}; expected {_VALID_WINDOWS}.")

    jax, jnp = get_jax(_SPEC_CTX), get_jnp(_SPEC_CTX)
    mat, trail_shape, work_dtype = _as_2d_signal(signals, ctx=_SPEC_CTX)
    n_time, n_channels = int(mat.shape[0]), int(mat.shape[1])
    if n_time < 2:
        raise ValueError(
            f"Expected at least 2 time points for PSD, got n_time={n_time}."
        )

    if n_per_seg is None:
        seg_len = min(n_time, 256) if n_time >= 8 else n_time
    else:
        seg_len = _validate_positive_int(n_per_seg, name="n_per_seg")
        if seg_len < 2 or seg_len > n_time:
            msg = f"Expected n_per_seg in [2, {n_time}], got {seg_len}."
            raise ValueError(msg)

    step = max(1, int(round(seg_len * (1.0 - ov))))
    starts = jnp.arange(0, n_time - seg_len + 1, step, dtype=jnp.int32)
    n_segments = int(starts.shape[0])

    if window == "hann":
        if seg_len > 2:
            grid = jnp.arange(seg_len, dtype=work_dtype)
            win = jnp.asarray(0.5, dtype=work_dtype) * (
                jnp.asarray(1.0, dtype=work_dtype)
                - jnp.cos(
                    jnp.asarray(2.0 * math.pi, dtype=work_dtype)
                    * grid
                    / jnp.asarray(float(seg_len - 1), dtype=work_dtype)
                )
            )
        else:
            win = jnp.ones((seg_len,), dtype=work_dtype)
    else:
        win = jnp.ones((seg_len,), dtype=work_dtype)

    win_power = jnp.sum(win * win)
    offsets = jnp.arange(seg_len, dtype=jnp.int32)

    def _segment_spec(start_idx: Any) -> Any:
        seg = mat[start_idx + offsets]
        seg_zm = seg - jnp.mean(seg, axis=0, keepdims=True)
        windowed = seg_zm * win[:, None]
        fft_vals = jnp.fft.rfft(windowed, axis=0)
        return jnp.real(fft_vals * jnp.conj(fft_vals)).astype(work_dtype)

    avg_power = jnp.mean(jax.vmap(_segment_spec)(starts), axis=0)
    scale = jnp.asarray(dt_val, dtype=work_dtype) / win_power
    psd_2d = avg_power * scale

    n_freq = int(psd_2d.shape[0])
    one_sided = (
        jnp.full((n_freq,), 2.0, dtype=work_dtype)
        .at[0]
        .set(jnp.asarray(1.0, dtype=work_dtype))
    )
    if seg_len % 2 == 0 and n_freq > 1:
        one_sided = one_sided.at[-1].set(jnp.asarray(1.0, dtype=work_dtype))
    psd_2d = psd_2d * one_sided[:, None]

    freqs = jnp.fft.rfftfreq(seg_len, d=dt_val).astype(work_dtype)
    psd_out = (
        psd_2d.reshape((n_freq,))
        if not trail_shape
        else psd_2d.reshape((n_freq, *trail_shape))
    )

    return SpectralDensityResult(
        frequencies=freqs,
        psd=psd_out,
        dt=dt_val,
        method="welch" if n_segments > 1 else "periodogram",
        n_segments=n_segments,
        segment_length=seg_len,
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=current_provenance(
            config={
                "metric": "power_spectral_density",
                "dt": dt_val,
                "n_per_seg": seg_len,
                "overlap": ov,
                "window": window,
                "n_segments": n_segments,
                "n_channels": n_channels,
                "dtype": str(work_dtype),
            }
        ),
    )


def psd_slope(
    signals: PyTree,
    *,
    dt: float,
    fmin: float | None = None,
    fmax: float | None = None,
    n_per_seg: int | None = None,
    interval_mass: float = 0.95,
    rng_key: PRNGKey | None = None,
    n_bootstrap: int = 200,
) -> MetricEstimate:
    """Fit signed log10-log10 spectral slope ``beta`` in ``P(f) ~ f^beta``."""

    mass = _validate_finite_float(interval_mass, name="interval_mass", unit_open=True)
    if fmin is not None:
        _validate_finite_float(fmin, name="fmin", positive=True)
    if fmax is not None:
        _validate_finite_float(fmax, name="fmax", positive=True)
    if fmin is not None and fmax is not None and float(fmax) <= float(fmin):
        raise ValueError(f"Expected fmax > fmin, got fmin={fmin!r}, fmax={fmax!r}.")

    import numpy as np

    psd_res = power_spectral_density(signals, dt=dt, n_per_seg=n_per_seg)
    freqs_np = np.asarray(psd_res.frequencies, dtype=np.float64)
    psd_arr = np.asarray(psd_res.psd, dtype=np.float64)
    psd_2d = (
        psd_arr[:, None]
        if psd_arr.ndim == 1
        else psd_arr.reshape((freqs_np.shape[0], -1))
    )

    freq_mask = freqs_np > 0.0
    if fmin is not None:
        freq_mask = freq_mask & (freqs_np >= float(fmin))
    if fmax is not None:
        freq_mask = freq_mask & (freqs_np <= float(fmax))

    selected_freqs = freqs_np[freq_mask]
    selected_psd = psd_2d[freq_mask]
    if selected_freqs.size < 3:
        return MetricEstimate(
            name="psd_slope",
            point=None,
            lower=None,
            upper=None,
            interval_mass=mass,
            interval_method="none",
            valid=False,
            warnings=(
                f"Expected at least 3 positive frequency bins in selection; "
                f"got {int(selected_freqs.size)}.",
            ),
            diagnostics={
                "n_freq_bins": int(selected_freqs.size),
                "fmin": None if fmin is None else float(fmin),
                "fmax": None if fmax is None else float(fmax),
            },
        )

    slopes: list[float] = []
    ses: list[float | None] = []
    r2s: list[float] = []
    for ch in range(selected_psd.shape[1]):
        ch_psd = selected_psd[:, ch]
        pos = np.isfinite(ch_psd) & (ch_psd > 0.0)
        if int(np.sum(pos)) < 3:
            slopes.append(float("nan"))
            ses.append(None)
            r2s.append(float("nan"))
            continue
        slope, _, se_val, r2 = _ols_slope_and_se(
            np.log10(selected_freqs[pos]), np.log10(ch_psd[pos])
        )
        slopes.append(slope)
        ses.append(se_val)
        r2s.append(float("nan") if r2 is None else float(r2))

    valid_ses = [s for s in ses if s is not None]
    fallback_se = valid_ses[0] if len(valid_ses) == 1 else None
    point, lower, upper, method, warn = _summarize_estimates(
        slopes,
        interval_mass=mass,
        rng_key=rng_key,
        n_bootstrap=n_bootstrap,
        fallback_se=fallback_se,
        fallback_method="ols_se",
    )
    valid = point is not None
    finite_r2 = [v for v in r2s if np.isfinite(v)]

    return MetricEstimate(
        name="psd_slope",
        point=point,
        lower=lower,
        upper=upper,
        interval_mass=mass,
        interval_method=method,
        valid=valid,
        warnings=warn
        if valid
        else (*warn, "Insufficient positive PSD bins across channels to fit slope."),
        diagnostics={
            "aperiodic_exponent": None if point is None else -float(point),
            "r_squared": float(np.mean(finite_r2)) if finite_r2 else None,
            "n_freq_bins": int(selected_freqs.size),
            "fmin": float(selected_freqs[0]),
            "fmax": float(selected_freqs[-1]),
            "per_channel": _export_pytree(slopes),
        },
    )
