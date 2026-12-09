"""Recursive SOE application, tolerance-driven pole selection, and scaled-tail fit.

All numerical imports are lazy. The legacy fitter remains in kernels.py so its
released objective and iteration rule can be used as a compatibility reference.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from math import isfinite, prod
from numbers import Integral
from typing import Any

from hpfracc._backend import (
    get_jax,
    get_jnp,
    is_tracer_conversion_error,
    validate_real_numeric_dtype,
)
from hpfracc.config import Provenance
from hpfracc.ops.orders import validate_order

_SOE_CTX = "hpfracc.ops sum-of-exponentials history"


@dataclass(frozen=True, slots=True)
class _SOEFit:
    rhos: Any
    coefficients: Any
    n: int
    kernel: str
    method: str
    exact_head: bool


@dataclass(frozen=True, slots=True)
class SOECandidateResult:
    """Measured approximation error for one candidate SOE pole count."""

    poles: int
    max_abs_error: float | None
    relative_l2_error: float | None
    finite: bool
    met_tolerance: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of the candidate record."""

        return asdict(self)


@dataclass(frozen=True, slots=True)
class SOESelectionResult:
    """Result of evaluating candidate SOE pole counts against a target tolerance."""

    kernel: str
    order: float
    n_samples: int
    tolerance: float
    converged: bool
    selected_poles: int | None
    selected_max_abs_error: float | None
    selected_relative_l2_error: float | None
    candidates: tuple[SOECandidateResult, ...]
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of the SOE selection record."""

        return {
            "kernel": self.kernel,
            "order": float(self.order),
            "n_samples": int(self.n_samples),
            "tolerance": float(self.tolerance),
            "converged": bool(self.converged),
            "selected_poles": (
                None if self.selected_poles is None else int(self.selected_poles)
            ),
            "selected_max_abs_error": self.selected_max_abs_error,
            "selected_relative_l2_error": self.selected_relative_l2_error,
            "candidates": [candidate.to_dict() for candidate in self.candidates],
            "metadata": self.metadata.to_dict(),
        }


def _validate_soe_config(n_poles: int, t_max: float, method: str) -> None:
    if isinstance(n_poles, bool) or not isinstance(n_poles, Integral) or n_poles < 1:
        raise ValueError("soe_poles / n_poles must be a positive integer.")
    if not isfinite(float(t_max)) or t_max <= 0:
        raise ValueError("soe_t_max / t_max must be finite and positive.")
    if method not in ("legacy", "scaled_tail"):
        raise ValueError(f"Unknown soe_fit: {method!r}; use 'legacy' or 'scaled_tail'.")


def _fit_soe(
    alpha: Any,
    n: int,
    *,
    n_poles: int,
    t_max: float,
    kernel: str,
    method: str = "legacy",
    dtype: Any = None,
) -> _SOEFit:
    _validate_soe_config(n_poles, t_max, method)
    if n < 1 or kernel not in ("l1", "gl"):
        raise ValueError("Expected positive fit length and kernel 'l1' or 'gl'.")
    if method == "legacy":
        jnp = get_jnp(_SOE_CTX)
        from hpfracc.ops.kernels import _soe_components

        alpha_in = (
            alpha
            if dtype is None
            else jnp.asarray(alpha, dtype=jnp.result_type(alpha, dtype, float))
        )
        rhos, coefficients = _soe_components(
            alpha_in,
            n,
            n_poles=n_poles,
            t_max=t_max,
            kernel=kernel,
        )
        return _SOEFit(rhos, coefficients, n, kernel, method, False)
    return _fit_scaled_tail(alpha, n, int(n_poles), kernel, dtype=dtype)


def _fit_scaled_tail(
    alpha: Any,
    n: int,
    n_poles: int,
    kernel: str,
    *,
    dtype: Any = None,
) -> _SOEFit:
    """Fit positive tails with O(poles^2) forward fitting workspace.

    L1 fits b[k] for k>=1. GL fits cumulative weights g[k], where
    g[0]=1 and g[k]=g[k-1]*(k-alpha)/k, then acts on increments including x[0].
    This avoids fitting a signed, cancellation-sensitive GL derivative kernel.
    Both retain lag zero exactly and fit sum(c[j]*rho[j]**(k-1)) for k>=1.
    """
    jax, jnp = get_jax(_SOE_CTX), get_jnp(_SOE_CTX)
    fit_dtype = jnp.result_type(alpha, float) if dtype is None else dtype
    target_kernel = "l1" if kernel == "l1" else "gl_prefix"
    with jax.ensure_compile_time_eval():
        a = jnp.asarray(alpha, dtype=fit_dtype)
        rates = jnp.exp(
            jnp.linspace(
                jnp.log(jnp.asarray(1 / (16 * n), dtype=fit_dtype)),
                jnp.log(jnp.asarray(8.0, dtype=fit_dtype)),
                n_poles,
            )
        )
        rhos = jnp.exp(-rates)
        if n == 1:
            return _SOEFit(
                rhos,
                jnp.zeros(n_poles, dtype=fit_dtype),
                n,
                target_kernel,
                "scaled_tail",
                True,
            )

        log_product = jnp.log(rhos[:, None]) + jnp.log(rhos[None, :])
        decays = log_product < 0
        safe_log = jnp.where(decays, log_product, -1.0)
        gram = jnp.where(
            decays,
            jnp.expm1((n - 1) * safe_log) / jnp.expm1(safe_log),
            jnp.asarray(n - 1, dtype=fit_dtype),
        )
        norms = jnp.sqrt(jnp.diag(gram))
        normalized = gram / (norms[:, None] * norms[None, :])
        lipschitz = jnp.max(jnp.sum(jnp.abs(normalized), axis=1))

        def accumulate(k: Any, state: Any) -> Any:
            rhs, basis, previous = state
            lag = jnp.asarray(k + 1, dtype=fit_dtype)
            if kernel == "l1":
                target = lag ** (1 - a) * jnp.expm1((1 - a) * jnp.log1p(1 / lag))
            else:
                target = previous * (lag - a) / lag
            return rhs + basis * target, basis * rhos, target

        rhs, _, _ = jax.lax.fori_loop(
            0,
            n - 1,
            accumulate,
            (
                jnp.zeros(n_poles, dtype=fit_dtype),
                jnp.ones(n_poles, dtype=fit_dtype),
                jnp.asarray(1.0, dtype=fit_dtype),
            ),
        )
        projected_rhs = rhs / norms

        def update(_: Any, coefficients: Any) -> Any:
            candidate = (
                coefficients
                - (
                    jnp.matmul(normalized, coefficients, precision="highest")
                    - projected_rhs
                )
                / lipschitz
            )
            # Use a threshold mask rather than jnp.maximum so reverse-mode AD
            # does not rely on exact float equality v == max(v, 0) across
            # separately autotuned GPU fusions; <= preserves NaN propagation.
            zeros = jnp.zeros_like(candidate)
            return jnp.where(candidate <= zeros, zeros, candidate)

        normalized_coefficients = jax.lax.fori_loop(
            0,
            400,
            update,
            jnp.zeros(n_poles, dtype=fit_dtype),
        )
        fitted_coefficients = normalized_coefficients / norms
    return _SOEFit(
        rhos,
        fitted_coefficients,
        n,
        target_kernel,
        "scaled_tail",
        True,
    )


def _validate_soe_scan(scan: str) -> None:
    if scan not in ("auto", "sequential", "parallel"):
        msg = (
            f"Unknown soe_scan: {scan!r}; use 'auto', 'sequential', or 'parallel'."
        )
        raise ValueError(msg)


def _signal_platform(signal: Any) -> str:
    jax = get_jax(_SOE_CTX)
    sharding = getattr(signal, "sharding", None)
    device_set = getattr(sharding, "device_set", None)
    if device_set:
        first_device = next(iter(device_set))
        platform = getattr(first_device, "platform", None)
        if isinstance(platform, str):
            return platform
    default_device = getattr(jax.config, "jax_default_device", None)
    default_platform = getattr(default_device, "platform", None)
    if isinstance(default_platform, str):
        return default_platform
    return str(jax.default_backend())


def _resolve_soe_scan(scan: str, n: int, signal: Any) -> str:
    _validate_soe_scan(scan)
    if scan in ("sequential", "parallel"):
        return scan
    if n < 64:
        return "sequential"
    platform = _signal_platform(signal)
    if platform in ("gpu", "cuda", "rocm", "tpu"):
        return "parallel"
    return "sequential"


def _select_soe_chunk_size(
    n: int,
    n_poles: int,
    n_features: int,
    itemsize: int,
    chunk_size: int | None = None,
) -> int:
    if chunk_size is not None:
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, Integral)
            or int(chunk_size) < 1
        ):
            raise ValueError("soe chunk_size must be a positive integer.")
        return min(int(chunk_size), max(1, n))

    budget_bytes = 32 * 1024 * 1024
    target = 256
    poles = max(1, int(n_poles))
    features = max(1, int(n_features))
    elem_bytes = max(1, int(itemsize))
    while target > 16 and target * poles * features * elem_bytes > budget_bytes:
        target //= 2
    return min(target, max(1, n))


def _soe_scan_details(
    values: Any,
    fit: _SOEFit,
    *,
    scan: str = "auto",
    chunk_size: int | None = None,
) -> tuple[str, int | None]:
    jnp = get_jnp(_SOE_CTX)
    signal = jnp.asarray(values)
    n = int(signal.shape[0])
    resolved = _resolve_soe_scan(scan, n, signal)
    n_features = prod(signal.shape[1:]) if signal.ndim > 1 else 1
    dtype = jnp.result_type(signal, fit.rhos, fit.coefficients)
    if chunk_size is not None:
        effective = _select_soe_chunk_size(
            n,
            int(fit.rhos.shape[0]),
            n_features,
            int(dtype.itemsize),
            chunk_size=chunk_size,
        )
    elif resolved == "parallel":
        effective = _select_soe_chunk_size(
            n,
            int(fit.rhos.shape[0]),
            n_features,
            int(dtype.itemsize),
        )
    else:
        effective = None

    if resolved == "parallel" and n >= 2 and effective is not None and effective >= 2:
        return "parallel", effective
    return "sequential", None


def _apply_soe_parallel(flat: Any, fit: _SOEFit, *, chunk_size: int) -> Any:
    """Apply fitted exponential terms via checkpointed chunked associative scan."""
    jax, jnp = get_jax(_SOE_CTX), get_jnp(_SOE_CTX)
    n, n_features = flat.shape
    n_poles = int(fit.rhos.shape[0])
    dtype = jnp.result_type(flat, fit.rhos, fit.coefficients)
    if n_features == 0:
        return jnp.zeros((n, 0), dtype=dtype)

    coeffs_d = fit.coefficients.astype(dtype)
    pad = (-n) % chunk_size
    padded = jnp.pad(flat, ((0, pad), (0, 0))) if pad else flat
    n_chunks = padded.shape[0] // chunk_size
    chunks = padded.reshape((n_chunks, chunk_size, n_features))
    a_base = jnp.broadcast_to(fit.rhos[None, :], (chunk_size, n_poles))

    def combine(prev: tuple[Any, Any], curr: tuple[Any, Any]) -> tuple[Any, Any]:
        a1, b1 = prev
        a2, b2 = curr
        return a2 * a1, a2[:, :, None] * b1 + b2

    def scan_chunk(h_prev: Any, chunk_x: Any) -> tuple[Any, Any]:
        x_d = chunk_x.astype(dtype)
        b_in = jnp.broadcast_to(x_d[:, None, :], (chunk_size, n_poles, n_features))
        a_loc, h_loc = jax.lax.associative_scan(combine, (a_base, b_in), axis=0)
        h_chunk = a_loc[:, :, None] * h_prev[None, :, :] + h_loc
        h_next = h_chunk[-1]
        if fit.exact_head:
            h_for_out = jnp.concatenate((h_prev[None, :, :], h_chunk[:-1]), axis=0)
            out = x_d + jnp.einsum(
                "p,jpf->jf", coeffs_d, h_for_out, precision="highest"
            )
        else:
            out = jnp.einsum(
                "p,jpf->jf", coeffs_d, h_chunk, precision="highest"
            )
        return h_next, out

    h0 = jnp.zeros((n_poles, n_features), dtype=dtype)
    _, out_chunks = jax.lax.scan(jax.checkpoint(scan_chunk), h0, chunks)
    return out_chunks.reshape((n_chunks * chunk_size, n_features))[:n]


def _apply_soe(
    values: Any,
    fit: _SOEFit,
    *,
    scan: str = "auto",
    chunk_size: int | None = None,
) -> Any:
    """Apply a fitted kernel with a poles-by-features recursive history state."""
    jax, jnp = get_jax(_SOE_CTX), get_jnp(_SOE_CTX)
    resolved_scan, effective_chunk = _soe_scan_details(
        values, fit, scan=scan, chunk_size=chunk_size
    )
    signal = jnp.asarray(values)
    if fit.kernel == "gl_prefix":
        signal = jnp.concatenate((signal[:1], signal[1:] - signal[:-1]), axis=0)
    flat = jnp.reshape(signal, (signal.shape[0], -1))
    if (
        resolved_scan == "parallel"
        and int(flat.shape[0]) >= 2
        and effective_chunk is not None
        and effective_chunk >= 2
    ):
        return jnp.reshape(
            _apply_soe_parallel(flat, fit, chunk_size=effective_chunk),
            signal.shape,
        )

    initial = jnp.zeros(
        (fit.rhos.shape[0], flat.shape[1]),
        dtype=jnp.result_type(signal, fit.rhos, fit.coefficients),
    )

    def step(history: Any, value: Any) -> Any:
        updated = fit.rhos[:, None] * history + value[None, :]
        out = (
            value + jnp.matmul(fit.coefficients, history, precision="highest")
            if fit.exact_head
            else jnp.matmul(fit.coefficients, updated, precision="highest")
        )
        return updated, out

    _, result = jax.lax.scan(step, initial, flat)
    return jnp.reshape(result, signal.shape)


def _kernel_errors(fit: _SOEFit, alpha: Any) -> tuple[Any, Any, Any]:
    """Stream actual residuals, avoiding cancellation in Gram-based objectives."""
    jax, jnp = get_jax(_SOE_CTX), get_jnp(_SOE_CTX)
    dtype = fit.rhos.dtype
    a = jnp.asarray(alpha, dtype=dtype)

    def step(k: Any, state: Any) -> Any:
        basis, previous, error_sq, target_sq, maximum = state
        lag = jnp.asarray(k, dtype=dtype)
        safe_lag = jnp.where(k > 0, lag, 1.0)
        if fit.kernel == "l1":
            target = safe_lag ** (1 - a) * jnp.expm1(
                (1 - a) * jnp.log1p(1 / safe_lag)
            )
        else:
            shift = 0 if fit.kernel == "gl_prefix" else 1
            target = previous * (lag - shift - a) / safe_lag
        target = jnp.where(k == 0, 1.0, target)
        fitted = jnp.matmul(fit.coefficients, basis, precision="highest")
        if fit.exact_head:
            fitted = jnp.where(k == 0, 1.0, fitted)
            basis = jnp.where(k == 0, basis, basis * fit.rhos)
        else:
            basis = basis * fit.rhos
        error = jnp.abs(fitted - target)
        return (
            basis,
            target,
            error_sq + error**2,
            target_sq + target**2,
            jnp.maximum(maximum, error),
        )

    zero, one = jnp.asarray(0.0, dtype=dtype), jnp.asarray(1.0, dtype=dtype)
    _, _, error_sq, target_sq, maximum = jax.lax.fori_loop(
        0,
        fit.n,
        step,
        (jnp.ones_like(fit.rhos), one, zero, zero, zero),
    )
    relative = jnp.sqrt(error_sq / target_sq)
    finite = (
        jnp.all(jnp.isfinite(fit.coefficients))
        & jnp.all(jnp.isfinite(fit.rhos))
        & jnp.isfinite(relative)
        & jnp.isfinite(maximum)
    )
    return maximum, relative, finite


def _soe_info(fit: _SOEFit, alpha: Any) -> dict[str, Any]:
    maximum, relative, finite = _kernel_errors(fit, alpha)

    def export(value: Any, *, boolean: bool = False) -> Any:
        try:
            concrete = bool(value) if boolean else float(value)
        except (TypeError, ValueError):
            return value
        return concrete if boolean or isfinite(concrete) else None

    return {
        "soe_fit": fit.method,
        "soe_application": "recursive",
        "soe_target_kernel": fit.kernel,
        "soe_exact_lag_zero": fit.exact_head,
        "soe_fit_samples": fit.n,
        "soe_kernel_max_abs_error": export(maximum),
        "soe_kernel_relative_l2_error": export(relative),
        "soe_fit_finite": export(finite, boolean=True),
    }


def select_soe_poles(
    order: float,
    n_samples: int,
    *,
    kernel: str = "l1",
    tol: float = 1e-3,
    candidates: Sequence[int] = (4, 8, 12, 16, 24, 32),
    dtype: Any = None,
) -> SOESelectionResult:
    """Evaluate all candidate pole counts and choose the smallest meeting ``tol``.

    Uses the ``scaled_tail`` fitter and exact streamed kernel residuals without
    assuming error decreases monotonically with pole count and without ever
    falling back to dense full-history convolution. Traced orders are rejected
    because discrete pole-count selection must be fixed outside ``jit``/``grad``.
    """

    ndim = getattr(order, "ndim", 0)
    if ndim != 0:
        raise ValueError(
            "select_soe_poles requires a scalar fractional order in (0, 1)."
        )
    try:
        alpha_scalar = validate_order(order)
    except TypeError as exc:
        if is_tracer_conversion_error(exc):
            raise ValueError(
                "select_soe_poles requires a concrete scalar order; select "
                "discrete soe_poles eagerly before jax.jit or jax.grad."
            ) from exc
        raise
    except ValueError as exc:
        if is_tracer_conversion_error(exc) or (
            exc.__cause__ is not None and is_tracer_conversion_error(exc.__cause__)
        ):
            raise ValueError(
                "select_soe_poles requires a concrete scalar order; select "
                "discrete soe_poles eagerly before jax.jit or jax.grad."
            ) from exc
        raise

    if (
        isinstance(n_samples, bool)
        or not isinstance(n_samples, Integral)
        or n_samples < 1
    ):
        raise ValueError(f"Expected positive integer n_samples, got {n_samples}.")
    if kernel not in ("l1", "gl"):
        raise ValueError(f"Expected kernel 'l1' or 'gl', got {kernel!r}.")

    tol_msg = f"Expected finite positive tolerance tol, got {tol}."
    if tol is None or isinstance(tol, (bool, complex, str, bytes)):
        raise ValueError(tol_msg)
    tol_dtype = getattr(tol, "dtype", None)
    if tol_dtype is not None:
        validate_real_numeric_dtype(tol_dtype, message=tol_msg)
    try:
        tol_val = float(tol)
    except (TypeError, ValueError) as exc:
        raise ValueError(tol_msg) from exc
    if not isfinite(tol_val) or not tol_val > 0.0:
        raise ValueError(tol_msg)

    bad_candidates_msg = (
        "soe_pole_candidates must be a non-empty sequence of positive ints."
    )
    if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
        raise ValueError(bad_candidates_msg)
    if len(candidates) == 0:
        raise ValueError(bad_candidates_msg)
    parsed_poles: list[int] = []
    for item in candidates:
        if isinstance(item, bool) or not isinstance(item, Integral) or int(item) < 1:
            raise ValueError(
                f"Every candidate pole count must be a positive integer; got {item!r}."
            )
        parsed_poles.append(int(item))
    sorted_poles = tuple(sorted(set(parsed_poles)))

    jax = get_jax(_SOE_CTX)
    jnp = get_jnp(_SOE_CTX)

    records: list[SOECandidateResult] = []
    chosen: SOECandidateResult | None = None
    with jax.ensure_compile_time_eval():
        fit_dtype = jnp.result_type(order, float) if dtype is None else dtype
        alpha_fit = jnp.asarray(alpha_scalar, dtype=fit_dtype)
        for poles in sorted_poles:
            fit = _fit_scaled_tail(alpha_fit, int(n_samples), poles, kernel)
            max_err, rel_err, is_finite = _kernel_errors(fit, alpha_fit)
            finite_flag = bool(is_finite)
            max_float = float(max_err)
            rel_float = float(rel_err)
            max_val = max_float if finite_flag and isfinite(max_float) else None
            rel_val = rel_float if finite_flag and isfinite(rel_float) else None
            met = finite_flag and max_val is not None and max_val <= tol_val
            record = SOECandidateResult(
                poles=poles,
                max_abs_error=max_val,
                relative_l2_error=rel_val,
                finite=finite_flag,
                met_tolerance=met,
            )
            records.append(record)
            if met and chosen is None:
                chosen = record

    return SOESelectionResult(
        kernel=kernel,
        order=alpha_scalar,
        n_samples=int(n_samples),
        tolerance=tol_val,
        converged=chosen is not None,
        selected_poles=None if chosen is None else chosen.poles,
        selected_max_abs_error=None if chosen is None else chosen.max_abs_error,
        selected_relative_l2_error=(
            None if chosen is None else chosen.relative_l2_error
        ),
        candidates=tuple(records),
    )
