"""Pure-Python deterministic SVG rendering utilities for ``hp.viz``."""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping, Sequence
from numbers import Integral
from typing import Any
from xml.sax.saxutils import escape

from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import Provenance, current_provenance

OKABE_ITO_PALETTE: tuple[str, ...] = (
    "#0072B2",
    "#D55E00",
    "#009E73",
    "#CC79A7",
    "#E69F00",
    "#56B4E9",
    "#000000",
)

_CANVAS_BG = "#FFFFFF"
_PLOT_BG = "#FAFBFD"
_BORDER = "#CBD5E1"
_GRID = "#E2E8F0"
_AXIS = "#334155"
_TEXT = "#0F172A"
_MUTED = "#475569"


def resolve_plot_provenance(
    provenance: Provenance | None, config: Mapping[str, Any]
) -> Provenance:
    """Attach runtime provenance only when JAX is already imported."""

    if provenance is not None:
        if not isinstance(provenance, Provenance):
            raise TypeError(
                f"Expected Provenance or None, got {type(provenance).__name__}."
            )
        return provenance
    cfg = dict(config)
    if "jax" in sys.modules:
        return current_provenance(config=cfg)
    return Provenance(config=cfg)


def validate_canvas_size(width: int, height: int) -> tuple[int, int]:
    """Validate integer SVG dimensions."""

    if isinstance(width, bool) or not isinstance(width, Integral) or int(width) < 120:
        raise ValueError(f"Expected integer width >= 120, got {width!r}.")
    if (
        isinstance(height, bool)
        or not isinstance(height, Integral)
        or int(height) < 100
    ):
        raise ValueError(f"Expected integer height >= 100, got {height!r}.")
    return int(width), int(height)


def _unwrap_array_like(value: Any) -> Any:
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return tolist()
    return value


def _coerce_float(val: Any, *, context: str) -> float:
    if isinstance(val, (bool, complex, str, bytes)) or val is None:
        raise ValueError(f"Expected finite real number in {context}, got {val!r}.")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Expected finite real number in {context}, got {val!r}."
        ) from exc
    if not math.isfinite(out):
        raise ValueError(f"Expected finite real number in {context}, got {val!r}.")
    return out


def as_1d_floats(values: Any, *, name: str) -> list[float]:
    """Convert a 1D array-like or sequence to finite Python floats."""

    raw = _unwrap_array_like(values)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"Expected 1D sequence for {name}.")
    out = [
        _coerce_float(item, context=f"{name}[{idx}]") for idx, item in enumerate(raw)
    ]
    if not out:
        raise ValueError(f"Expected non-empty sequence for {name}.")
    return out


def flatten_floats(values: Any, *, name: str) -> list[float]:
    """Flatten nested numeric sequences into a list of finite floats."""

    raw = _unwrap_array_like(values)
    out: list[float] = []

    def _walk(node: Any) -> None:
        if isinstance(node, (str, bytes)):
            raise ValueError(f"Expected numeric sequence for {name}, got {node!r}.")
        if isinstance(node, Sequence):
            for item in node:
                _walk(item)
            return
        out.append(_coerce_float(node, context=name))

    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
        raise ValueError(f"Expected numeric sequence for {name}.")
    _walk(raw)
    if not out:
        raise ValueError(f"Expected non-empty numeric values for {name}.")
    return out


def as_series_matrix(x_len: int, y_values: Any, *, name: str) -> list[list[float]]:
    """Normalize ``(T,)``, ``(T, C)``, or ``(C, T)`` into C series of length T."""

    raw = _unwrap_array_like(y_values)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or not raw:
        raise ValueError(f"Expected non-empty sequence or 2D array for {name}.")

    first = _unwrap_array_like(raw[0])
    if not isinstance(first, Sequence) or isinstance(first, (str, bytes)):
        vec = [
            _coerce_float(item, context=f"{name}[{idx}]")
            for idx, item in enumerate(raw)
        ]
        if len(vec) != x_len:
            raise ValueError(
                f"Expected {name} length {x_len} matching independent axis, "
                f"got {len(vec)}."
            )
        return [vec]

    rows = [as_1d_floats(row, name=f"{name}[{idx}]") for idx, row in enumerate(raw)]
    row_len = len(rows[0])
    for idx, row in enumerate(rows[1:], start=1):
        if len(row) != row_len:
            raise ValueError(
                f"Inconsistent row length at {name}[{idx}]: {len(row)} != {row_len}."
            )

    if len(rows) == x_len:
        # Leading time axis (T, C) -> transpose into C series of length T.
        return [[rows[t][c] for t in range(x_len)] for c in range(row_len)]
    if row_len == x_len:
        # Already a sequence of C series each of length T.
        return rows
    raise ValueError(
        f"Expected {name} shape ({x_len}, C) or (C, {x_len}); "
        f"got ({len(rows)}, {row_len})."
    )


def as_2d_square_matrix(matrix: Any, *, name: str) -> list[list[float]]:
    """Validate and convert a 2D finite square matrix to nested lists."""

    raw = _unwrap_array_like(matrix)
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence) or not raw:
        raise ValueError(f"Expected non-empty 2D matrix for {name}.")
    rows = [as_1d_floats(row, name=f"{name}[{idx}]") for idx, row in enumerate(raw)]
    n = len(rows)
    for idx, row in enumerate(rows):
        if len(row) != n:
            raise ValueError(
                f"Expected square ({n}, {n}) matrix for {name}; row {idx} has "
                f"length {len(row)}."
            )
    return rows


def normalize_bounds(lo: float, hi: float) -> tuple[float, float]:
    """Expand degenerate constant intervals smoothly for plotting."""

    if not math.isfinite(lo) or not math.isfinite(hi):
        raise ValueError("Axis bounds must be finite.")
    if hi < lo:
        lo, hi = hi, lo
    if hi - lo <= 1e-12 * max(1.0, abs(lo), abs(hi)):
        pad = max(abs(lo) * 0.1, 0.5)
        return lo - pad, hi + pad
    pad = (hi - lo) * 0.04
    return lo - pad, hi + pad


def linear_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    if count <= 1:
        return [0.5 * (lo + hi)]
    step = (hi - lo) / (count - 1)
    return [lo + idx * step for idx in range(count)]


def format_tick(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    abs_v = abs(val)
    if abs_v >= 1000.0 or abs_v < 1e-2:
        return f"{val:.2e}"
    if abs_v >= 10.0:
        return f"{val:.1f}"
    return f"{val:.3g}"


def format_log10_tick(exp_val: float) -> str:
    return format_tick(10.0**exp_val)


def interpolate_color(t: float, *, diverging: bool) -> str:
    """Map normalized ``t`` in ``[0, 1]`` to an accessible RGB hex string."""

    t_clamped = max(0.0, min(1.0, t))
    if diverging:
        # Blue (#2166AC) -> Off-white (#F7F7F7) -> Vermilion (#B2182B)
        if t_clamped <= 0.5:
            u = t_clamped * 2.0
            c0, c1 = (33, 102, 172), (247, 247, 247)
        else:
            u = (t_clamped - 0.5) * 2.0
            c0, c1 = (247, 247, 247), (178, 24, 43)
    else:
        # Pale Ice (#F7FBFF) -> Deep Blue (#084594)
        u = t_clamped
        c0, c1 = (247, 251, 255), (8, 69, 148)
    r = round(c0[0] + u * (c1[0] - c0[0]))
    g = round(c0[1] + u * (c1[1] - c0[1]))
    b = round(c0[2] + u * (c1[2] - c0[2]))
    return f"#{r:02x}{g:02x}{b:02x}"


def svg_header(width: int, height: int, *, title: str) -> list[str]:
    safe_title = escape(title, {'"': "&quot;"})
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{safe_title}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="{_CANVAS_BG}" />',
        f'<text x="{width / 2:.1f}" y="24" text-anchor="middle" '
        f'font-family="sans-serif" font-size="14" font-weight="600" '
        f'fill="{_TEXT}">{escape(title)}</text>',
    ]


def svg_footer(width: int, height: int) -> list[str]:
    note = NON_CLINICAL_DISCLAIMER.split(";")[0] + "."
    if len(note) > 95:
        note = "Research software model output only; non-clinical."
    return [
        f'<text x="{width - 12}" y="{height - 8}" text-anchor="end" '
        f'font-family="sans-serif" font-size="9" fill="{_MUTED}">'
        f"{escape(note)}</text>",
        "</svg>",
    ]


def svg_axes_frame(
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    *,
    x_ticks: Sequence[tuple[float, str]],
    y_ticks: Sequence[tuple[float, str]],
    xlabel: str,
    ylabel: str,
) -> list[str]:
    lines = [
        f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{pw:.2f}" height="{ph:.2f}" '
        f'fill="{_PLOT_BG}" stroke="{_BORDER}" stroke-width="1" />'
    ]
    for frac, label in y_ticks:
        py = y0 + (1.0 - frac) * ph
        lines.append(
            f'<line x1="{x0:.2f}" y1="{py:.2f}" x2="{x0 + pw:.2f}" y2="{py:.2f}" '
            f'stroke="{_GRID}" stroke-width="1" />'
        )
        lines.append(
            f'<text x="{x0 - 8:.2f}" y="{py + 3.5:.2f}" text-anchor="end" '
            f'font-family="sans-serif" font-size="10" fill="{_MUTED}">'
            f"{escape(label)}</text>"
        )
    for frac, label in x_ticks:
        px = x0 + frac * pw
        lines.append(
            f'<line x1="{px:.2f}" y1="{y0:.2f}" x2="{px:.2f}" y2="{y0 + ph:.2f}" '
            f'stroke="{_GRID}" stroke-width="1" />'
        )
        lines.append(
            f'<text x="{px:.2f}" y="{y0 + ph + 15:.2f}" text-anchor="middle" '
            f'font-family="sans-serif" font-size="10" fill="{_MUTED}">'
            f"{escape(label)}</text>"
        )
    lines.append(
        f'<line x1="{x0:.2f}" y1="{y0 + ph:.2f}" x2="{x0 + pw:.2f}" '
        f'y2="{y0 + ph:.2f}" stroke="{_AXIS}" stroke-width="1.2" />'
    )
    lines.append(
        f'<line x1="{x0:.2f}" y1="{y0:.2f}" x2="{x0:.2f}" y2="{y0 + ph:.2f}" '
        f'stroke="{_AXIS}" stroke-width="1.2" />'
    )
    lines.append(
        f'<text x="{x0 + pw / 2:.2f}" y="{y0 + ph + 33:.2f}" text-anchor="middle" '
        f'font-family="sans-serif" font-size="11" fill="{_TEXT}">'
        f"{escape(xlabel)}</text>"
    )
    ty = y0 + ph / 2
    tx = max(14.0, x0 - 44.0)
    lines.append(
        f'<text x="{tx:.2f}" y="{ty:.2f}" text-anchor="middle" '
        f'transform="rotate(-90 {tx:.2f} {ty:.2f})" '
        f'font-family="sans-serif" font-size="11" fill="{_TEXT}">'
        f"{escape(ylabel)}</text>"
    )
    return lines


def svg_legend(
    x: float,
    y: float,
    entries: Sequence[tuple[str, str]],
) -> list[str]:
    if not entries:
        return []
    lines: list[str] = []
    cur_y = y
    for label, color in entries:
        lines.append(
            f'<rect x="{x:.2f}" y="{cur_y - 7:.2f}" width="12" height="4" '
            f'rx="1" fill="{color}" />'
        )
        lines.append(
            f'<text x="{x + 17:.2f}" y="{cur_y - 2:.2f}" '
            f'font-family="sans-serif" font-size="10" fill="{_TEXT}">'
            f"{escape(label)}</text>"
        )
        cur_y += 16.0
    return lines
