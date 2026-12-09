"""Dependency-free SVG visualization helpers and optional Matplotlib hooks."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import Provenance
from hpfracc.viz._svg import (
    OKABE_ITO_PALETTE,
    as_1d_floats,
    as_2d_square_matrix,
    as_series_matrix,
    flatten_floats,
    format_log10_tick,
    format_tick,
    interpolate_color,
    linear_ticks,
    normalize_bounds,
    resolve_plot_provenance,
    svg_axes_frame,
    svg_footer,
    svg_header,
    svg_legend,
    validate_canvas_size,
)


@dataclass(frozen=True, slots=True)
class PlotArtifact:
    """Structured SVG plot container with non-clinical provenance metadata."""

    kind: str
    title: str
    svg: str
    width: int
    height: int
    series_count: int
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    metadata: dict[str, Any] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=Provenance)

    def svg_sha256(self) -> str:
        """Return the SHA-256 hex digest of the rendered SVG text."""

        return hashlib.sha256(self.svg.encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> Path:
        """Save the rendered SVG document to ``path``."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.svg, encoding="utf-8")
        return target

    def to_dict(self, *, include_svg: bool = False) -> dict[str, Any]:
        """Return a JSON-safe representation of the plot artifact metadata."""

        payload: dict[str, Any] = {
            "kind": self.kind,
            "title": self.title,
            "width": int(self.width),
            "height": int(self.height),
            "series_count": int(self.series_count),
            "svg_sha256": self.svg_sha256(),
            "disclaimer": self.disclaimer,
            "metadata": dict(self.metadata),
            "provenance": self.provenance.to_dict(),
        }
        if include_svg:
            payload["svg"] = self.svg
        json.dumps(payload, allow_nan=False)
        return payload


def _resolve_labels(
    labels: Sequence[str] | None, n_series: int, *, prefix: str
) -> list[str]:
    if labels is None:
        return [f"{prefix} {idx}" for idx in range(n_series)]
    if isinstance(labels, (str, bytes)) or not isinstance(labels, Sequence):
        raise ValueError("Expected sequence of string labels.")
    out = [str(item) for item in labels]
    if len(out) != n_series:
        raise ValueError(
            f"Expected {n_series} labels matching series count, got {len(out)}."
        )
    return out


def _plot_geometry(
    width: int, height: int, *, has_legend: bool
) -> tuple[float, float, float, float]:
    x0 = min(68.0, max(44.0, width * 0.1))
    y0 = 42.0
    right = 135.0 if has_legend and width >= 360 else 22.0
    bottom = 58.0
    pw = max(40.0, width - x0 - right)
    ph = max(40.0, height - y0 - bottom)
    return x0, y0, pw, ph


def _render_polyline_points(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    x_lo: float,
    x_hi: float,
    y_lo: float,
    y_hi: float,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
) -> str:
    pts: list[str] = []
    for xv, yv in zip(xs, ys, strict=True):
        px = x0 + ((xv - x_lo) / (x_hi - x_lo)) * pw
        py = y0 + (1.0 - (yv - y_lo) / (y_hi - y_lo)) * ph
        pts.append(f"{px:.2f},{py:.2f}")
    return " ".join(pts)


def plot_trajectory(
    ts: Any,
    trajectories: Any,
    *,
    labels: Sequence[str] | None = None,
    lower: Any | None = None,
    upper: Any | None = None,
    title: str = "Trajectory",
    xlabel: str = "Time",
    ylabel: str = "State",
    width: int = 720,
    height: int = 400,
    ax: Any = None,
    provenance: Provenance | None = None,
) -> PlotArtifact:
    """Render time-series trajectories and optional interval bands as SVG."""

    w, h = validate_canvas_size(width, height)
    t_vals = as_1d_floats(ts, name="ts")
    series = as_series_matrix(len(t_vals), trajectories, name="trajectories")
    resolved_labels = _resolve_labels(labels, len(series), prefix="series")

    lo_vals = as_1d_floats(lower, name="lower") if lower is not None else None
    hi_vals = as_1d_floats(upper, name="upper") if upper is not None else None
    if (lo_vals is None) != (hi_vals is None):
        raise ValueError("Provide both lower and upper bounds, or neither.")
    if lo_vals is not None and hi_vals is not None:
        if len(lo_vals) != len(t_vals) or len(hi_vals) != len(t_vals):
            raise ValueError("Expected lower and upper bounds to match ts length.")

    all_y = [val for curve in series for val in curve]
    if lo_vals is not None and hi_vals is not None:
        all_y.extend(lo_vals)
        all_y.extend(hi_vals)

    x_lo, x_hi = normalize_bounds(min(t_vals), max(t_vals))
    y_lo, y_hi = normalize_bounds(min(all_y), max(all_y))
    has_legend = labels is not None or len(series) > 1
    x0, y0, pw, ph = _plot_geometry(w, h, has_legend=has_legend)

    x_ticks = [
        ((v - x_lo) / (x_hi - x_lo), format_tick(v))
        for v in linear_ticks(x_lo, x_hi, 5)
    ]
    y_ticks = [
        ((v - y_lo) / (y_hi - y_lo), format_tick(v))
        for v in linear_ticks(y_lo, y_hi, 5)
    ]

    lines = svg_header(w, h, title=title)
    lines.extend(
        svg_axes_frame(
            x0,
            y0,
            pw,
            ph,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            xlabel=xlabel,
            ylabel=ylabel,
        )
    )

    if lo_vals is not None and hi_vals is not None and len(t_vals) >= 2:
        top_pts = _render_polyline_points(
            t_vals,
            hi_vals,
            x_lo=x_lo,
            x_hi=x_hi,
            y_lo=y_lo,
            y_hi=y_hi,
            x0=x0,
            y0=y0,
            pw=pw,
            ph=ph,
        )
        bot_pts = _render_polyline_points(
            list(reversed(t_vals)),
            list(reversed(lo_vals)),
            x_lo=x_lo,
            x_hi=x_hi,
            y_lo=y_lo,
            y_hi=y_hi,
            x0=x0,
            y0=y0,
            pw=pw,
            ph=ph,
        )
        lines.append(
            f'<polygon points="{top_pts} {bot_pts}" '
            f'fill="{OKABE_ITO_PALETTE[0]}" fill-opacity="0.16" stroke="none" />'
        )

    legend_entries: list[tuple[str, str]] = []
    for idx, (curve, label) in enumerate(zip(series, resolved_labels, strict=True)):
        color = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
        legend_entries.append((label, color))
        if len(t_vals) >= 2:
            pts = _render_polyline_points(
                t_vals,
                curve,
                x_lo=x_lo,
                x_hi=x_hi,
                y_lo=y_lo,
                y_hi=y_hi,
                x0=x0,
                y0=y0,
                pw=pw,
                ph=ph,
            )
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'points="{pts}" />'
            )
        else:
            px = x0 + ((t_vals[0] - x_lo) / (x_hi - x_lo)) * pw
            py = y0 + (1.0 - (curve[0] - y_lo) / (y_hi - y_lo)) * ph
            lines.append(
                f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.5" fill="{color}" />'
            )

    if has_legend:
        lines.extend(svg_legend(x0 + pw + 12.0, y0 + 14.0, legend_entries))
    lines.extend(svg_footer(w, h))

    if ax is not None:
        for idx, (curve, label) in enumerate(zip(series, resolved_labels, strict=True)):
            ax.plot(
                t_vals,
                curve,
                label=label,
                color=OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)],
            )
        if lo_vals is not None and hi_vals is not None and hasattr(ax, "fill_between"):
            ax.fill_between(t_vals, lo_vals, hi_vals, alpha=0.2)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if has_legend and hasattr(ax, "legend"):
            ax.legend()

    meta = {
        "n_time": len(t_vals),
        "n_series": len(series),
        "labels": resolved_labels,
        "has_interval": lo_vals is not None,
    }
    prov = resolve_plot_provenance(provenance, {"plot_kind": "trajectory", **meta})
    return PlotArtifact(
        kind="trajectory",
        title=title,
        svg="\n".join(lines) + "\n",
        width=w,
        height=h,
        series_count=len(series),
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=meta,
        provenance=prov,
    )


def _extract_slope_fit(slope_fit: Any) -> tuple[float | None, float | None]:
    if slope_fit is None:
        return None, None
    if hasattr(slope_fit, "point"):
        pt = slope_fit.point
        if pt is None:
            return None, None
        return float(pt), None
    if isinstance(slope_fit, Sequence) and not isinstance(slope_fit, (str, bytes)):
        items = list(slope_fit)
        if len(items) != 2:
            raise ValueError("Expected slope_fit pair (slope, log10_intercept).")
        s_val = float(items[0])
        b_val = float(items[1])
        if not (math.isfinite(s_val) and math.isfinite(b_val)):
            raise ValueError("Expected finite slope_fit pair.")
        return s_val, b_val
    s_val = float(slope_fit)
    if not math.isfinite(s_val):
        raise ValueError(f"Expected finite slope_fit, got {slope_fit!r}.")
    return s_val, None


def plot_spectrum(
    frequencies: Any,
    psd: Any,
    *,
    labels: Sequence[str] | None = None,
    slope_fit: Any = None,
    log_scale: bool = True,
    title: str = "Power Spectral Density",
    xlabel: str = "Frequency",
    ylabel: str = "PSD",
    width: int = 720,
    height: int = 400,
    ax: Any = None,
    provenance: Provenance | None = None,
) -> PlotArtifact:
    """Render linear or log-log power spectral density curves as SVG."""

    if not isinstance(log_scale, bool):
        raise ValueError(f"Expected boolean log_scale, got {log_scale!r}.")
    w, h = validate_canvas_size(width, height)
    freq_vals = as_1d_floats(frequencies, name="frequencies")
    series = as_series_matrix(len(freq_vals), psd, name="psd")
    resolved_labels = _resolve_labels(labels, len(series), prefix="channel")
    slope_val, intercept_val = _extract_slope_fit(slope_fit)

    plotted_series: list[tuple[list[float], list[float], str, str]] = []
    all_x: list[float] = []
    all_y: list[float] = []
    for idx, (curve, label) in enumerate(zip(series, resolved_labels, strict=True)):
        xs: list[float] = []
        ys: list[float] = []
        for fv, pv in zip(freq_vals, curve, strict=True):
            if log_scale:
                if fv > 0.0 and pv > 0.0:
                    lx = math.log10(fv)
                    ly = math.log10(pv)
                    xs.append(lx)
                    ys.append(ly)
            else:
                xs.append(fv)
                ys.append(pv)
        if xs:
            all_x.extend(xs)
            all_y.extend(ys)
            plotted_series.append(
                (xs, ys, label, OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)])
            )

    if not plotted_series:
        raise ValueError(
            "Expected positive frequencies and PSD values when log_scale=True."
        )

    x_lo, x_hi = normalize_bounds(min(all_x), max(all_x))
    y_lo, y_hi = normalize_bounds(min(all_y), max(all_y))
    has_legend = labels is not None or len(plotted_series) > 1 or slope_val is not None
    x0, y0, pw, ph = _plot_geometry(w, h, has_legend=has_legend)

    fmt_x = format_log10_tick if log_scale else format_tick
    fmt_y = format_log10_tick if log_scale else format_tick
    x_ticks = [
        ((v - x_lo) / (x_hi - x_lo), fmt_x(v)) for v in linear_ticks(x_lo, x_hi, 5)
    ]
    y_ticks = [
        ((v - y_lo) / (y_hi - y_lo), fmt_y(v)) for v in linear_ticks(y_lo, y_hi, 5)
    ]

    lines = svg_header(w, h, title=title)
    lines.extend(
        svg_axes_frame(
            x0,
            y0,
            pw,
            ph,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            xlabel=xlabel,
            ylabel=ylabel,
        )
    )

    legend_entries: list[tuple[str, str]] = []
    for xs, ys, label, color in plotted_series:
        legend_entries.append((label, color))
        if len(xs) >= 2:
            pts = _render_polyline_points(
                xs,
                ys,
                x_lo=x_lo,
                x_hi=x_hi,
                y_lo=y_lo,
                y_hi=y_hi,
                x0=x0,
                y0=y0,
                pw=pw,
                ph=ph,
            )
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" '
                f'points="{pts}" />'
            )
        else:
            px = x0 + ((xs[0] - x_lo) / (x_hi - x_lo)) * pw
            py = y0 + (1.0 - (ys[0] - y_lo) / (y_hi - y_lo)) * ph
            lines.append(
                f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3.5" fill="{color}" />'
            )

    if slope_val is not None and log_scale and len(plotted_series[0][0]) >= 2:
        ref_x, ref_y, _, _ = plotted_series[0]
        if intercept_val is None:
            mean_x = sum(ref_x) / len(ref_x)
            mean_y = sum(ref_y) / len(ref_y)
            intercept_val = mean_y - slope_val * mean_x
        fx0, fx1 = ref_x[0], ref_x[-1]
        fy0 = intercept_val + slope_val * fx0
        fy1 = intercept_val + slope_val * fx1
        fit_pts = _render_polyline_points(
            [fx0, fx1],
            [max(y_lo, min(y_hi, fy0)), max(y_lo, min(y_hi, fy1))],
            x_lo=x_lo,
            x_hi=x_hi,
            y_lo=y_lo,
            y_hi=y_hi,
            x0=x0,
            y0=y0,
            pw=pw,
            ph=ph,
        )
        lines.append(
            f'<polyline fill="none" stroke="#111827" stroke-width="1.8" '
            f'stroke-dasharray="5,4" points="{fit_pts}" />'
        )
        legend_entries.append((f"slope {slope_val:.2f}", "#111827"))

    if has_legend:
        lines.extend(svg_legend(x0 + pw + 12.0, y0 + 14.0, legend_entries))
    lines.extend(svg_footer(w, h))

    if ax is not None:
        for xs, ys, label, color in plotted_series:
            raw_x = [10.0**v if log_scale else v for v in xs]
            raw_y = [10.0**v if log_scale else v for v in ys]
            if log_scale and hasattr(ax, "loglog"):
                ax.loglog(raw_x, raw_y, label=label, color=color)
            else:
                ax.plot(raw_x, raw_y, label=label, color=color)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        if has_legend and hasattr(ax, "legend"):
            ax.legend()

    meta = {
        "n_frequencies": len(freq_vals),
        "n_series": len(plotted_series),
        "log_scale": log_scale,
        "slope_fit": slope_val,
    }
    prov = resolve_plot_provenance(provenance, {"plot_kind": "spectrum", **meta})
    return PlotArtifact(
        kind="spectrum",
        title=title,
        svg="\n".join(lines) + "\n",
        width=w,
        height=h,
        series_count=len(plotted_series),
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=meta,
        provenance=prov,
    )


def plot_connectome(
    connectome: Any,
    *,
    title: str = "Synthetic Connectome",
    width: int = 520,
    height: int = 520,
    ax: Any = None,
    provenance: Provenance | None = None,
) -> PlotArtifact:
    """Render a synthetic connectivity matrix (and optional module borders) as SVG."""

    w, h = validate_canvas_size(width, height)
    adj_raw = getattr(connectome, "adjacency", connectome)
    module_raw = getattr(connectome, "module_ids", None)
    mat = as_2d_square_matrix(adj_raw, name="connectome")
    n = len(mat)

    flat = [val for row in mat for val in row]
    min_val, max_val = min(flat), max(flat)
    diverging = min_val < 0.0
    if diverging:
        bound = max(abs(min_val), abs(max_val), 1e-12)
        c_lo, c_hi = -bound, bound
    else:
        c_lo = 0.0
        c_hi = max(max_val, 1e-12)

    pad_x = 46.0
    pad_y = 42.0
    colorbar_space = 82.0
    size = max(40.0, min(w - pad_x - colorbar_space, h - pad_y - 44.0))
    cell = size / n
    grid_x = (w - colorbar_space - size + pad_x) / 2.0
    grid_y = pad_y

    lines = svg_header(w, h, title=title)
    lines.append(
        f'<rect x="{grid_x:.2f}" y="{grid_y:.2f}" width="{size:.2f}" '
        f'height="{size:.2f}" fill="#FFFFFF" stroke="#334155" stroke-width="1" />'
    )
    for row_idx, row in enumerate(mat):
        cy = grid_y + row_idx * cell
        for col_idx, val in enumerate(row):
            cx = grid_x + col_idx * cell
            norm = (val - c_lo) / (c_hi - c_lo)
            color = interpolate_color(norm, diverging=diverging)
            lines.append(
                f'<rect x="{cx:.2f}" y="{cy:.2f}" width="{cell + 0.2:.2f}" '
                f'height="{cell + 0.2:.2f}" fill="{color}" />'
            )

    module_boundaries = 0
    if module_raw is not None:
        m_tolist = getattr(module_raw, "tolist", None)
        mods = list(m_tolist() if callable(m_tolist) else module_raw)
        if len(mods) == n:
            for idx in range(1, n):
                if mods[idx] != mods[idx - 1]:
                    module_boundaries += 1
                    pos_x = grid_x + idx * cell
                    pos_y = grid_y + idx * cell
                    lines.append(
                        f'<line x1="{pos_x:.2f}" y1="{grid_y:.2f}" x2="{pos_x:.2f}" '
                        f'y2="{grid_y + size:.2f}" stroke="#0F172A" '
                        f'stroke-width="1.2" stroke-opacity="0.7" />'
                    )
                    lines.append(
                        f'<line x1="{grid_x:.2f}" y1="{pos_y:.2f}" '
                        f'x2="{grid_x + size:.2f}" y2="{pos_y:.2f}" stroke="#0F172A" '
                        f'stroke-width="1.2" stroke-opacity="0.7" />'
                    )

    # Discrete 16-step colorbar
    cb_x = grid_x + size + 16.0
    cb_w = 14.0
    n_steps = 16
    step_h = size / n_steps
    for s_idx in range(n_steps):
        frac = 1.0 - (s_idx + 0.5) / n_steps
        cb_color = interpolate_color(frac, diverging=diverging)
        by = grid_y + s_idx * step_h
        lines.append(
            f'<rect x="{cb_x:.2f}" y="{by:.2f}" width="{cb_w:.2f}" '
            f'height="{step_h + 0.4:.2f}" fill="{cb_color}" />'
        )
    lines.append(
        f'<rect x="{cb_x:.2f}" y="{grid_y:.2f}" width="{cb_w:.2f}" height="{size:.2f}" '
        f'fill="none" stroke="#334155" stroke-width="0.8" />'
    )
    for frac, val in ((1.0, c_hi), (0.5, 0.5 * (c_lo + c_hi)), (0.0, c_lo)):
        ly = grid_y + (1.0 - frac) * size + 3.5
        lines.append(
            f'<text x="{cb_x + cb_w + 5:.2f}" y="{ly:.2f}" font-family="sans-serif" '
            f'font-size="10" fill="#334155">{escape(format_tick(val))}</text>'
        )
    lines.append(
        f'<text x="{grid_x + size / 2:.2f}" y="{grid_y + size + 18:.2f}" '
        f'text-anchor="middle" font-family="sans-serif" font-size="11" fill="#0F172A">'
        f"Source Node Index (N={n})</text>"
    )
    lines.extend(svg_footer(w, h))

    if ax is not None:
        if hasattr(ax, "imshow"):
            ax.imshow(mat, aspect="equal")
        ax.set_title(title)

    meta = {
        "n_nodes": n,
        "min_weight": min_val,
        "max_weight": max_val,
        "diverging": diverging,
        "module_boundaries": module_boundaries,
    }
    prov = resolve_plot_provenance(provenance, {"plot_kind": "connectome", **meta})
    return PlotArtifact(
        kind="connectome",
        title=title,
        svg="\n".join(lines) + "\n",
        width=w,
        height=h,
        series_count=1,
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=meta,
        provenance=prov,
    )


def _linear_quantile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, n - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def plot_posterior(
    samples: Any,
    *,
    bins: int = 24,
    reference_value: float | None = None,
    credible_mass: float = 0.9,
    title: str = "Posterior Distribution",
    xlabel: str = "Parameter",
    ylabel: str = "Density",
    width: int = 720,
    height: int = 400,
    ax: Any = None,
    provenance: Provenance | None = None,
) -> PlotArtifact:
    """Render a posterior sample histogram, credible interval, and mean marker."""

    if isinstance(bins, bool) or not isinstance(bins, Integral) or int(bins) < 1:
        raise ValueError(f"Expected positive integer bins, got {bins!r}.")
    n_bins = int(bins)
    mass = float(credible_mass)
    if not math.isfinite(mass) or not (0.0 < mass < 1.0):
        raise ValueError(f"Expected credible_mass in (0, 1), got {credible_mass!r}.")
    if reference_value is not None:
        ref = float(reference_value)
        if not math.isfinite(ref):
            raise ValueError(
                f"Expected finite reference_value, got {reference_value!r}."
            )
    else:
        ref = None

    w, h = validate_canvas_size(width, height)
    vals = flatten_floats(samples, name="samples")
    if len(vals) < 2:
        raise ValueError(f"Expected at least 2 posterior samples, got {len(vals)}.")

    sorted_vals = sorted(vals)
    mean_val = sum(vals) / len(vals)
    alpha_tail = 0.5 * (1.0 - mass)
    ci_lo = _linear_quantile(sorted_vals, alpha_tail)
    ci_hi = _linear_quantile(sorted_vals, 1.0 - alpha_tail)

    s_min, s_max = sorted_vals[0], sorted_vals[-1]
    if s_max - s_min <= 1e-12 * max(1.0, abs(s_min)):
        n_bins = 1
        pad = max(0.05 * max(1.0, abs(s_min)), 1e-3)
        edges = [s_min - pad, s_max + pad]
        densities = [1.0 / (2.0 * pad)]
    else:
        bin_w = (s_max - s_min) / n_bins
        edges = [s_min + idx * bin_w for idx in range(n_bins + 1)]
        counts = [0] * n_bins
        for v in vals:
            b_idx = min(n_bins - 1, max(0, int((v - s_min) / bin_w)))
            counts[b_idx] += 1
        total = len(vals) * bin_w
        densities = [cnt / total for cnt in counts]

    raw_x_lo = edges[0] if ref is None else min(edges[0], ref)
    raw_x_hi = edges[-1] if ref is None else max(edges[-1], ref)
    x_lo, x_hi = normalize_bounds(raw_x_lo, raw_x_hi)
    y_max = max(max(densities), 1e-12) * 1.12
    y_lo, y_hi = 0.0, y_max

    x0, y0, pw, ph = _plot_geometry(w, h, has_legend=True)
    x_ticks = [
        ((v - x_lo) / (x_hi - x_lo), format_tick(v))
        for v in linear_ticks(x_lo, x_hi, 5)
    ]
    y_ticks = [
        ((v - y_lo) / (y_hi - y_lo), format_tick(v))
        for v in linear_ticks(y_lo, y_hi, 5)
    ]

    lines = svg_header(w, h, title=title)
    lines.extend(
        svg_axes_frame(
            x0,
            y0,
            pw,
            ph,
            x_ticks=x_ticks,
            y_ticks=y_ticks,
            xlabel=xlabel,
            ylabel=ylabel,
        )
    )

    # Shaded credible interval band
    ci_x0 = x0 + ((ci_lo - x_lo) / (x_hi - x_lo)) * pw
    ci_x1 = x0 + ((ci_hi - x_lo) / (x_hi - x_lo)) * pw
    lines.append(
        f'<rect x="{ci_x0:.2f}" y="{y0:.2f}" width="{max(1.0, ci_x1 - ci_x0):.2f}" '
        f'height="{ph:.2f}" fill="{OKABE_ITO_PALETTE[2]}" fill-opacity="0.14" />'
    )

    for b_idx, density in enumerate(densities):
        bx0 = x0 + ((edges[b_idx] - x_lo) / (x_hi - x_lo)) * pw
        bx1 = x0 + ((edges[b_idx + 1] - x_lo) / (x_hi - x_lo)) * pw
        bh = (density / y_hi) * ph
        by = y0 + ph - bh
        lines.append(
            f'<rect x="{bx0:.2f}" y="{by:.2f}" width="{max(1.0, bx1 - bx0 - 0.6):.2f}" '
            f'height="{bh:.2f}" fill="{OKABE_ITO_PALETTE[0]}" fill-opacity="0.78" '
            f'stroke="#FFFFFF" stroke-width="0.6" />'
        )

    mean_x = x0 + ((mean_val - x_lo) / (x_hi - x_lo)) * pw
    lines.append(
        f'<line x1="{mean_x:.2f}" y1="{y0:.2f}" x2="{mean_x:.2f}" y2="{y0 + ph:.2f}" '
        f'stroke="#0F172A" stroke-width="2" />'
    )
    legend_entries = [
        ("posterior", OKABE_ITO_PALETTE[0]),
        (f"{int(round(mass * 100))}% CI", OKABE_ITO_PALETTE[2]),
        ("mean", "#0F172A"),
    ]
    if ref is not None:
        ref_x = x0 + ((ref - x_lo) / (x_hi - x_lo)) * pw
        lines.append(
            f'<line x1="{ref_x:.2f}" y1="{y0:.2f}" x2="{ref_x:.2f}" '
            f'y2="{y0 + ph:.2f}" stroke="{OKABE_ITO_PALETTE[1]}" '
            f'stroke-width="2" stroke-dasharray="5,4" />'
        )
        legend_entries.append(("reference", OKABE_ITO_PALETTE[1]))

    lines.extend(svg_legend(x0 + pw + 12.0, y0 + 14.0, legend_entries))
    lines.extend(svg_footer(w, h))

    if ax is not None:
        if hasattr(ax, "hist"):
            ax.hist(
                vals, bins=n_bins, density=True, alpha=0.75, color=OKABE_ITO_PALETTE[0]
            )
        if hasattr(ax, "axvline"):
            ax.axvline(mean_val, color="#0F172A", label="mean")
            if ref is not None:
                ax.axvline(
                    ref, color=OKABE_ITO_PALETTE[1], linestyle="--", label="reference"
                )
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    meta = {
        "n_samples": len(vals),
        "bins": n_bins,
        "mean": mean_val,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
        "credible_mass": mass,
        "reference_value": ref,
    }
    prov = resolve_plot_provenance(provenance, {"plot_kind": "posterior", **meta})
    return PlotArtifact(
        kind="posterior",
        title=title,
        svg="\n".join(lines) + "\n",
        width=w,
        height=h,
        series_count=1,
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=meta,
        provenance=prov,
    )


def plot_benchmark(
    labels: Sequence[str],
    values: Any,
    *,
    errors: Any | None = None,
    title: str = "Benchmark Comparison",
    xlabel: str = "Benchmark",
    ylabel: str = "Value",
    horizontal: bool = False,
    width: int = 720,
    height: int = 420,
    ax: Any = None,
    provenance: Provenance | None = None,
) -> PlotArtifact:
    """Render a vertical or horizontal bar chart of benchmark measurements as SVG."""

    if not isinstance(horizontal, bool):
        raise ValueError(f"Expected boolean horizontal flag, got {horizontal!r}.")
    w, h = validate_canvas_size(width, height)
    if (
        isinstance(labels, (str, bytes))
        or not isinstance(labels, Sequence)
        or not labels
    ):
        raise ValueError("Expected non-empty sequence of benchmark labels.")
    label_list = [str(item) for item in labels]
    if any(not item.strip() for item in label_list):
        raise ValueError("Expected non-empty benchmark label strings.")
    val_list = as_1d_floats(values, name="values")
    if len(val_list) != len(label_list):
        raise ValueError(
            f"Expected {len(label_list)} values matching labels, got {len(val_list)}."
        )
    if errors is not None:
        err_list = as_1d_floats(errors, name="errors")
        if len(err_list) != len(label_list):
            raise ValueError(
                f"Expected {len(label_list)} errors matching labels, "
                f"got {len(err_list)}."
            )
        if any(err < 0.0 for err in err_list):
            raise ValueError("Expected non-negative benchmark error bars.")
    else:
        err_list = None

    n = len(label_list)
    lows = [
        v - (err_list[i] if err_list is not None else 0.0)
        for i, v in enumerate(val_list)
    ]
    highs = [
        v + (err_list[i] if err_list is not None else 0.0)
        for i, v in enumerate(val_list)
    ]
    v_min = min(0.0, min(lows))
    v_max = max(0.0, max(highs))
    if v_max - v_min <= 1e-12:
        v_max = v_min + 1.0
    else:
        v_max += 0.1 * (v_max - v_min)
        if v_min < 0.0:
            v_min -= 0.08 * (v_max - v_min)

    x0 = (
        min(130.0, max(78.0, w * 0.18)) if horizontal else min(68.0, max(44.0, w * 0.1))
    )
    y0 = 42.0
    right = 28.0
    bottom = 58.0
    pw = max(40.0, w - x0 - right)
    ph = max(40.0, h - y0 - bottom)

    lines = svg_header(w, h, title=title)
    if horizontal:
        x_ticks = [
            ((v - v_min) / (v_max - v_min), format_tick(v))
            for v in linear_ticks(v_min, v_max, 5)
        ]
        lines.extend(
            svg_axes_frame(
                x0,
                y0,
                pw,
                ph,
                x_ticks=x_ticks,
                y_ticks=(),
                xlabel=ylabel,
                ylabel=xlabel,
            )
        )
        slot = ph / n
        bar_h = max(6.0, slot * 0.62)
        base_x = x0 + ((0.0 - v_min) / (v_max - v_min)) * pw
        for idx, (lab, val) in enumerate(zip(label_list, val_list, strict=True)):
            color = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
            cy = y0 + (idx + 0.5) * slot
            vx = x0 + ((val - v_min) / (v_max - v_min)) * pw
            rx = min(base_x, vx)
            rw = max(1.0, abs(vx - base_x))
            lines.append(
                f'<rect x="{rx:.2f}" y="{cy - bar_h / 2:.2f}" width="{rw:.2f}" '
                f'height="{bar_h:.2f}" fill="{color}" fill-opacity="0.88" />'
            )
            lines.append(
                f'<text x="{x0 - 8:.2f}" y="{cy + 3.5:.2f}" text-anchor="end" '
                f'font-family="sans-serif" font-size="10" fill="#0F172A">'
                f"{escape(lab)}</text>"
            )
            if err_list is not None:
                ex_lo = x0 + ((val - err_list[idx] - v_min) / (v_max - v_min)) * pw
                ex_hi = x0 + ((val + err_list[idx] - v_min) / (v_max - v_min)) * pw
                lines.append(
                    f'<line x1="{ex_lo:.2f}" y1="{cy:.2f}" '
                    f'x2="{ex_hi:.2f}" y2="{cy:.2f}" '
                    f'stroke="#0F172A" stroke-width="1.5" />'
                )
    else:
        y_ticks = [
            ((v - v_min) / (v_max - v_min), format_tick(v))
            for v in linear_ticks(v_min, v_max, 5)
        ]
        lines.extend(
            svg_axes_frame(
                x0,
                y0,
                pw,
                ph,
                x_ticks=(),
                y_ticks=y_ticks,
                xlabel=xlabel,
                ylabel=ylabel,
            )
        )
        slot = pw / n
        bar_w = max(8.0, slot * 0.58)
        base_y = y0 + (1.0 - (0.0 - v_min) / (v_max - v_min)) * ph
        for idx, (lab, val) in enumerate(zip(label_list, val_list, strict=True)):
            color = OKABE_ITO_PALETTE[idx % len(OKABE_ITO_PALETTE)]
            cx = x0 + (idx + 0.5) * slot
            vy = y0 + (1.0 - (val - v_min) / (v_max - v_min)) * ph
            ry = min(base_y, vy)
            rh = max(1.0, abs(vy - base_y))
            lines.append(
                f'<rect x="{cx - bar_w / 2:.2f}" y="{ry:.2f}" width="{bar_w:.2f}" '
                f'height="{rh:.2f}" fill="{color}" fill-opacity="0.88" />'
            )
            lines.append(
                f'<text x="{cx:.2f}" y="{y0 + ph + 15:.2f}" text-anchor="middle" '
                f'font-family="sans-serif" font-size="10" fill="#0F172A">'
                f"{escape(lab)}</text>"
            )
            if err_list is not None:
                ey_lo = (
                    y0 + (1.0 - (val - err_list[idx] - v_min) / (v_max - v_min)) * ph
                )
                ey_hi = (
                    y0 + (1.0 - (val + err_list[idx] - v_min) / (v_max - v_min)) * ph
                )
                lines.append(
                    f'<line x1="{cx:.2f}" y1="{ey_hi:.2f}" '
                    f'x2="{cx:.2f}" y2="{ey_lo:.2f}" '
                    f'stroke="#0F172A" stroke-width="1.5" />'
                )
    lines.extend(svg_footer(w, h))

    if ax is not None:
        if horizontal and hasattr(ax, "barh"):
            ax.barh(label_list, val_list, xerr=err_list)
        elif hasattr(ax, "bar"):
            ax.bar(label_list, val_list, yerr=err_list)
        ax.set_title(title)
        ax.set_xlabel(ylabel if horizontal else xlabel)
        ax.set_ylabel(xlabel if horizontal else ylabel)

    meta = {
        "n_bars": n,
        "labels": label_list,
        "horizontal": horizontal,
        "has_errors": err_list is not None,
    }
    prov = resolve_plot_provenance(provenance, {"plot_kind": "benchmark", **meta})
    return PlotArtifact(
        kind="benchmark",
        title=title,
        svg="\n".join(lines) + "\n",
        width=w,
        height=h,
        series_count=n,
        disclaimer=NON_CLINICAL_DISCLAIMER,
        metadata=meta,
        provenance=prov,
    )
