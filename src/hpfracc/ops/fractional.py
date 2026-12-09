"""Uniform-grid fractional derivative operators.

The v0.1 implementations intentionally use explicit full-history
discretisations. They are baseline numerical references, not yet optimized
large-scale kernels.
"""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral
from typing import Any

from hpfracc._backend import (
    get_jnp,
    is_tracer_conversion_error,
    validate_positive_dt,
    validate_real_numeric_dtype,
)
from hpfracc.ops._quadrature import _power_interval_moments, _time_difference
from hpfracc.ops._soe import (
    _apply_soe,
    _fit_soe,
    _soe_info,
    _soe_scan_details,
    _validate_soe_config,
    _validate_soe_scan,
    select_soe_poles,
)
from hpfracc.ops._special import _rgamma1p
from hpfracc.ops.base import HistoryMethod, OperatorFamily, OperatorInfo, OperatorResult
from hpfracc.ops.kernels import (
    _gl_weights,
    _history_convolution,
    _l1_weights,
)
from hpfracc.ops.kernels import (
    _lower_triangular_history_matrix as _lower_triangular_history_matrix,
)
from hpfracc.ops.orders import as_order

_OPS_CTX = "hpfracc.ops numerical operators"

_SOE_VECTOR_MSG = (
    "history='soe' does not support vector / per-state fractional orders in v0.1; "
    "use history='full', 'fft', or 'short_memory'."
)
_NONUNIFORM_NON_CAPUTO_MSG = (
    "non-uniform grids (t=) are supported only for caputo in v0.1; "
    "grunwald_letnikov / riemann_liouville require a uniform dt."
)
_NONUNIFORM_HISTORY_MSG = (
    "non-uniform grids (t=) support only history='full'; the L1 weights on a "
    "non-uniform grid are not Toeplitz, so fft / short_memory / soe do not apply."
)
_NONUNIFORM_VECTOR_MSG = (
    "non-uniform grids (t=) support only a scalar fractional order in v0.1."
)
_DT_XOR_T_MSG = (
    "Provide exactly one of dt (uniform grid) or t (non-uniform node array)."
)


def grunwald_letnikov(
    x: Any,
    *,
    dt: float | None = None,
    t: Any | None = None,
    order: float,
    history: HistoryMethod | str = HistoryMethod.FULL,
    window_steps: int = 64,
    soe_poles: int = 8,
    soe_t_max: float | None = None,
    soe_fit: str = "legacy",
    soe_tol: float | None = None,
    soe_pole_candidates: Sequence[int] = (4, 8, 12, 16, 24, 32),
    soe_scan: str = "auto",
    return_info: bool = False,
) -> Any:
    """Approximate a Grunwald-Letnikov fractional derivative.

    Parameters
    ----------
    x:
        Samples with leading time axis ``(time, ...)``.
    dt:
        Uniform timestep. Must be positive.
    t:
        Not supported: the Grunwald-Letnikov discretisation is a uniform-shift
        operator with no non-uniform-grid analog. Passing ``t`` raises
        ``NotImplementedError``; use a uniform ``dt``.
    order:
        Fractional order(s) satisfying ``0 < order < 1`` elementwise. A scalar
        applies one order to every state component; a per-state order
        broadcastable to the trailing state shape ``x.shape[1:]`` gives each
        component its own order, applied independently. ``"soe"`` history does not
        support per-state orders.
    history:
        History convolution strategy.  ``"full"`` (default) uses the dense
        lower-triangular matrix; ``"fft"`` uses an FFT-accelerated causal
        convolution; ``"short_memory"`` truncates history to ``window_steps``;
        ``"soe"`` uses a sum-of-exponentials kernel approximation.  All
        alternatives are opt-in and validated against the ``"full"`` reference.
    window_steps:
        Number of recent time steps retained when ``history="short_memory"``.
        Direct windowed convolution uses only these weights, without a dense
        history matrix. Work is ``O(time * window_steps * features)`` for a window
        shorter than the signal. Truncation remains an explicit approximation.
    soe_poles:
        Number of exponential poles when ``history="soe"``.
    soe_t_max:
        Finite positive physical horizon, defaulting to ``n_steps * dt``. The
        dimensionless pole construction cancels this horizon mathematically;
        it is not an independent fit-accuracy control.
    soe_fit:
        ``"legacy"`` retains the released fit; ``"scaled_tail"`` uses an exact
        lag-zero term and a normalized nonnegative fit to the positive cumulative
        GL kernel, applied to increments including the initial value. Both use
        recursive exponential histories. SOE remains scalar-order and approximate;
        fixed pole/iteration counts do not guarantee convergence or fit accuracy.

    Returns
    -------
    Any
        Approximation with the same shape as ``x``.

    Notes
    -----
    The implementation uses the full-history GL convolution

    ``dt**(-alpha) * sum_{k=0}^{n} w_k x[n-k]``

    with recurrence ``w_0 = 1`` and
    ``w_k = w_{k-1} * (k - 1 - alpha) / k``.
    """

    if t is not None:
        raise NotImplementedError(_NONUNIFORM_NON_CAPUTO_MSG)
    alpha = as_order(order)
    _validate_dt(dt)
    history_method = HistoryMethod(history)
    _validate_soe_scan(soe_scan)
    if history_method is HistoryMethod.SHORT_MEMORY:
        window_steps = _normalize_window_steps(window_steps)

    jnp = get_jnp(_OPS_CTX)
    values = jnp.asarray(x)
    _validate_time_axis(values)

    n_time = values.shape[0]
    alpha_w, alpha_s, is_vector = _prepare_order(alpha, values.shape[1:])
    weight_dtype = jnp.result_type(values.real.dtype, alpha_w, float)
    alpha_w_typed = jnp.asarray(alpha_w, dtype=weight_dtype)
    alpha_s_typed = jnp.asarray(alpha_s, dtype=weight_dtype)
    extra_diagnostics: dict[str, Any] = {}
    if history_method is not HistoryMethod.SOE and soe_tol is not None:
        raise ValueError("soe_tol is only valid when history='soe'.")
    if history_method is HistoryMethod.SOE:
        if is_vector:
            raise NotImplementedError(_SOE_VECTOR_MSG)
        t_max = (n_time * dt) if soe_t_max is None else float(soe_t_max)
        active_poles, selection_info = _resolve_soe_poles(
            alpha,
            n_time,
            kernel="gl",
            soe_poles=soe_poles,
            soe_t_max=t_max,
            soe_fit=soe_fit,
            soe_tol=soe_tol,
            soe_pole_candidates=soe_pole_candidates,
            dtype=weight_dtype,
        )
        fit = _fit_soe(
            alpha,
            n_time,
            n_poles=active_poles,
            t_max=t_max,
            kernel="gl",
            method=soe_fit,
            dtype=weight_dtype,
        )
        conv = _apply_soe(values, fit, scan=soe_scan)
        if return_info:
            alpha_fit = jnp.asarray(alpha, dtype=weight_dtype)
            resolved_scan, chunk_used = _soe_scan_details(
                values, fit, scan=soe_scan
            )
            extra_diagnostics = {
                **_soe_info(fit, alpha_fit),
                "soe_poles": active_poles,
                "soe_t_max": t_max,
                "soe_scan": resolved_scan,
                **(
                    {"soe_chunk_size": chunk_used}
                    if chunk_used is not None
                    else {}
                ),
                **(
                    {"soe_selection": selection_info}
                    if selection_info is not None
                    else {}
                ),
            }
    elif history_method is HistoryMethod.SHORT_MEMORY:
        n_weights = min(int(window_steps), n_time)
        weights = _gl_weights(alpha_w_typed, n_weights)
        conv = _history_convolution(
            values, weights, history=history, window_steps=window_steps
        )
        if return_info:
            extra_diagnostics = {"window_steps": int(window_steps)}
    else:
        weights = _gl_weights(alpha_w_typed, n_time)
        conv = _history_convolution(
            values, weights, history=history, window_steps=window_steps
        )
    dt_typed = jnp.asarray(dt, dtype=weight_dtype)
    result = conv / (dt_typed**alpha_s_typed)
    if return_info:
        return OperatorResult(
            values=result,
            operator_info=_operator_info(
                family=OperatorFamily.GRUNWALD_LETNIKOV,
                method=_history_method_label(
                    OperatorFamily.GRUNWALD_LETNIKOV, history_method
                ),
                alpha=alpha,
                dt=dt,
                n_steps=n_time,
                history=history_method,
                diagnostics=extra_diagnostics,
            ),
        )
    return result


def riemann_liouville(
    x: Any,
    *,
    dt: float | None = None,
    t: Any | None = None,
    order: float,
    history: HistoryMethod | str = HistoryMethod.FULL,
    window_steps: int = 64,
    soe_poles: int = 8,
    soe_t_max: float | None = None,
    soe_fit: str = "legacy",
    soe_tol: float | None = None,
    soe_pole_candidates: Sequence[int] = (4, 8, 12, 16, 24, 32),
    soe_scan: str = "auto",
    return_info: bool = False,
) -> Any:
    """Approximate a Riemann-Liouville fractional derivative.

    Passing ``t`` (a non-uniform node array) raises ``NotImplementedError``: v0.1
    computes RL through the uniform-grid Grunwald-Letnikov discretisation, which
    has no non-uniform analog. Use a uniform ``dt``.

    The Grunwald-Letnikov full-history convolution is, for ``0 < order < 1`` on a
    uniform grid with zero history before ``t = 0``, a first-order ``O(dt)``
    consistent discretisation of the lower-terminal Riemann-Liouville derivative.
    v0.1 therefore computes the RL derivative *through* the GL discretisation;
    the two share an implementation by design, not as an unverified assumption.

    Correctness is validated against the analytic RL reference
    ``hp.ops.riemann_liouville_power_law`` -- including the constant case, where
    the RL derivative is ``t**(-order) / Gamma(1 - order)`` and is nonzero,
    distinguishing it from the Caputo derivative.

    SOE uses the same ``soe_fit`` policies and recursive application as
    :func:`grunwald_letnikov`; ``"scaled_tail"`` fits the positive cumulative GL
    kernel and applies it to increments including the initial value.
    """

    if t is not None:
        raise NotImplementedError(_NONUNIFORM_NON_CAPUTO_MSG)
    result = grunwald_letnikov(
        x,
        dt=dt,
        order=order,
        history=history,
        window_steps=window_steps,
        soe_poles=soe_poles,
        soe_t_max=soe_t_max,
        soe_fit=soe_fit,
        soe_tol=soe_tol,
        soe_pole_candidates=soe_pole_candidates,
        soe_scan=soe_scan,
        return_info=return_info,
    )
    if return_info:
        diagnostics = dict(result.operator_info.diagnostics)
        history_method = HistoryMethod(history)
        result = result.values
        return OperatorResult(
            values=result,
            operator_info=_operator_info(
                family=OperatorFamily.RIEMANN_LIOUVILLE,
                method=_history_method_label(
                    OperatorFamily.RIEMANN_LIOUVILLE, history_method
                ),
                alpha=as_order(order),
                dt=dt,
                n_steps=result.shape[0],
                history=history_method,
                warnings=(
                    "v0.1 Riemann-Liouville is computed through the first-order "
                    "GL full-history uniform-grid discretisation.",
                ),
                diagnostics=diagnostics,
            ),
        )
    return result


def caputo(
    x: Any,
    *,
    dt: float | None = None,
    t: Any | None = None,
    order: float,
    history: HistoryMethod | str = HistoryMethod.FULL,
    window_steps: int = 64,
    soe_poles: int = 8,
    soe_t_max: float | None = None,
    soe_fit: str = "legacy",
    soe_tol: float | None = None,
    soe_pole_candidates: Sequence[int] = (4, 8, 12, 16, 24, 32),
    soe_scan: str = "auto",
    return_info: bool = False,
) -> Any:
    """Approximate a Caputo fractional derivative with the L1 scheme.

    Provide **exactly one** of ``dt`` (a uniform timestep) or ``t`` (an array of
    time nodes for a non-uniform / graded grid). The non-uniform path uses the L1
    product-integration weights derived from the actual node spacings, reducing
    exactly to the uniform ``b_k`` weights on an equispaced grid. It is
    full-history only (``history='full'``) and supports a scalar order only; the
    fft / short_memory / soe accelerations and per-state orders are uniform-grid
    features.

    Parameters
    ----------
    x:
        Samples with leading time axis ``(time, ...)``.
    dt:
        Uniform timestep. Must be positive. Mutually exclusive with ``t``.
    t:
        Time nodes of shape ``(time,)``, strictly increasing, one per sample in
        ``x``. Selects the non-uniform Caputo L1 path. Mutually exclusive with
        ``dt``.
    order:
        Fractional order(s) satisfying ``0 < order < 1`` elementwise. A scalar
        applies one order to every state component; a per-state order
        broadcastable to the trailing state shape ``x.shape[1:]`` gives each
        component its own order, applied independently. ``"soe"`` history and the
        non-uniform (``t=``) path do not support per-state orders.
    history:
        History convolution strategy.  ``"full"`` (default) uses the dense
        lower-triangular matrix; ``"fft"`` uses an FFT-accelerated causal
        convolution on the L1 increments; ``"short_memory"`` truncates history to
        ``window_steps``; ``"soe"`` uses a sum-of-exponentials kernel
        approximation.  All alternatives are opt-in and validated against the
        ``"full"`` reference.
    window_steps:
        Number of recent time steps retained when ``history="short_memory"``.
        Direct windowed convolution acts on the last ``window_steps`` increments
        without constructing a dense history matrix. Work is
        ``O(time * window_steps * features)`` for a window shorter than the signal.
        The discarded full-history contribution is not generally negligible.
    soe_poles:
        Number of exponential poles when ``history="soe"``.
    soe_t_max:
        Finite positive physical horizon, defaulting to ``n_steps * dt``. The
        dimensionless pole construction cancels this horizon mathematically;
        it is not an independent fit-accuracy control.
    soe_fit:
        ``"legacy"`` retains the released fit; ``"scaled_tail"`` uses an exact
        lag-zero term and a normalized nonnegative fit to the positive L1 tail.
        Both apply the fitted kernel recursively to signal increments. SOE is
        scalar-order and approximate; fixed pole/iteration counts do not guarantee
        convergence or fit accuracy.

    Returns
    -------
    Any
        Approximation with the same shape as ``x``. The first sample is zero
        because the L1 history integral has no elapsed interval at ``t=0``.
    """

    alpha = as_order(order)

    jnp = get_jnp(_OPS_CTX)
    values = jnp.asarray(x)
    _validate_time_axis(values)
    n_time = values.shape[0]

    if (dt is None) == (t is None):
        raise ValueError(_DT_XOR_T_MSG)
    if t is not None:
        _validate_soe_scan(soe_scan)
        return _caputo_nonuniform_op(
            values,
            t,
            alpha,
            history=history,
            soe_tol=soe_tol,
            return_info=return_info,
        )

    _validate_dt(dt)
    history_method = HistoryMethod(history)
    _validate_soe_scan(soe_scan)
    if history_method is HistoryMethod.SHORT_MEMORY:
        window_steps = _normalize_window_steps(window_steps)
    if history_method is not HistoryMethod.SOE and soe_tol is not None:
        raise ValueError("soe_tol is only valid when history='soe'.")
    if n_time == 1:
        extra_diagnostics: dict[str, Any] = {"grid": "uniform"}
        weight_dtype = jnp.result_type(values.real.dtype, alpha, float)
        if history_method is HistoryMethod.SOE:
            t_max = n_time * dt if soe_t_max is None else float(soe_t_max)
            if jnp.asarray(alpha).ndim != 0:
                raise NotImplementedError(_SOE_VECTOR_MSG)
            active_poles, selection_info = _resolve_soe_poles(
                alpha,
                1,
                kernel="l1",
                soe_poles=soe_poles,
                soe_t_max=t_max,
                soe_fit=soe_fit,
                soe_tol=soe_tol,
                soe_pole_candidates=soe_pole_candidates,
                dtype=weight_dtype,
            )
            extra_diagnostics.update(
                {
                    "soe_fit": soe_fit,
                    "soe_application": "empty_history",
                    "soe_poles": active_poles,
                    "soe_t_max": t_max,
                    "soe_scan": "sequential",
                    **(
                        {"soe_selection": selection_info}
                        if selection_info is not None
                        else {}
                    ),
                }
            )
        elif history_method is HistoryMethod.SHORT_MEMORY:
            extra_diagnostics["window_steps"] = int(window_steps)
        out_dtype = (
            jnp.result_type(values.dtype, weight_dtype)
            if jnp.issubdtype(values.dtype, jnp.inexact)
            else weight_dtype
        )
        result = jnp.asarray(0.0, dtype=out_dtype) * values.astype(out_dtype)
        if return_info:
            return OperatorResult(
                values=result,
                operator_info=_operator_info(
                    family=OperatorFamily.CAPUTO,
                    method=_history_method_label(
                        OperatorFamily.CAPUTO, history_method
                    ),
                    alpha=alpha,
                    dt=dt,
                    n_steps=n_time,
                    history=history_method,
                    diagnostics=extra_diagnostics,
                ),
            )
        return result

    alpha_w, alpha_s, is_vector = _prepare_order(alpha, values.shape[1:])
    weight_dtype = jnp.result_type(values.real.dtype, alpha_w, float)
    alpha_w_typed = jnp.asarray(alpha_w, dtype=weight_dtype)
    alpha_s_typed = jnp.asarray(alpha_s, dtype=weight_dtype)
    increments = values[1:] - values[:-1]
    extra_diagnostics = {"grid": "uniform"}
    if history_method is HistoryMethod.SOE:
        if is_vector:
            raise NotImplementedError(_SOE_VECTOR_MSG)
        t_max = (n_time * dt) if soe_t_max is None else float(soe_t_max)
        n_inc = n_time - 1
        active_poles, selection_info = _resolve_soe_poles(
            alpha,
            n_inc,
            kernel="l1",
            soe_poles=soe_poles,
            soe_t_max=t_max,
            soe_fit=soe_fit,
            soe_tol=soe_tol,
            soe_pole_candidates=soe_pole_candidates,
            dtype=weight_dtype,
        )
        fit = _fit_soe(
            alpha,
            n_inc,
            n_poles=active_poles,
            t_max=t_max,
            kernel="l1",
            method=soe_fit,
            dtype=weight_dtype,
        )
        tail = _apply_soe(increments, fit, scan=soe_scan)
        if return_info:
            alpha_fit = jnp.asarray(alpha, dtype=weight_dtype)
            resolved_scan, chunk_used = _soe_scan_details(
                increments, fit, scan=soe_scan
            )
            extra_diagnostics.update(
                {
                    **_soe_info(fit, alpha_fit),
                    "soe_poles": active_poles,
                    "soe_t_max": t_max,
                    "soe_scan": resolved_scan,
                    **(
                        {"soe_chunk_size": chunk_used}
                        if chunk_used is not None
                        else {}
                    ),
                    **(
                        {"soe_selection": selection_info}
                        if selection_info is not None
                        else {}
                    ),
                }
            )
    elif history_method is HistoryMethod.SHORT_MEMORY:
        n_weights = min(int(window_steps), n_time - 1)
        weights = _l1_weights(alpha_w_typed, n_weights)
        tail = _history_convolution(
            increments, weights, history=history, window_steps=window_steps
        )
        if return_info:
            extra_diagnostics["window_steps"] = int(window_steps)
    else:
        weights = _l1_weights(alpha_w_typed, n_time - 1)
        tail = _history_convolution(
            increments, weights, history=history, window_steps=window_steps
        )
    dt_typed = jnp.asarray(dt, dtype=weight_dtype)
    scale = _rgamma1p(1.0 - alpha_s_typed) / (dt_typed**alpha_s_typed)
    tail = tail * scale
    result = jnp.concatenate([jnp.zeros_like(tail[:1]), tail], axis=0)
    if return_info:
        return OperatorResult(
            values=result,
            operator_info=_operator_info(
                family=OperatorFamily.CAPUTO,
                method=_history_method_label(
                    OperatorFamily.CAPUTO, history_method
                ),
                alpha=alpha,
                dt=dt,
                n_steps=n_time,
                history=history_method,
                diagnostics=extra_diagnostics,
            ),
        )
    return result


def _prepare_order(alpha: Any, trail_shape: tuple[int, ...]) -> tuple[Any, Any, bool]:
    """Split a (possibly vector) order into weight-axis and scaling forms.

    Returns ``(alpha_weights, alpha_scale, is_vector)``. For a scalar order both
    forms are the scalar itself and ``is_vector`` is ``False``. For a per-state
    order broadcast to the trailing state shape ``trail_shape``, ``alpha_weights``
    is flattened to ``(m,)`` so it indexes the per-feature weight columns, while
    ``alpha_scale`` keeps the trailing shape so that ``dt ** alpha_scale`` and the
    Gamma normalisation broadcast against ``(time, *trail_shape)`` arrays.
    """

    jnp = get_jnp(_OPS_CTX)
    a = jnp.asarray(alpha)
    if a.ndim == 0:
        return a, a, False
    a_trail = jnp.broadcast_to(a, trail_shape)
    return a_trail.reshape(-1), a_trail, True


def _normalize_order_field(alpha: Any) -> Any:
    """Render an order as a JSON-friendly scalar/tuple for ``OperatorInfo``.

    Concrete scalars become ``float``; concrete arrays become a tuple of floats.
    A traced order (under ``jax.grad``/``jit`` with ``return_info=True``) is
    returned unchanged as a best-effort fallback.
    """

    import numpy as np

    try:
        concrete = np.asarray(alpha, dtype=float)
    except (TypeError, ValueError):
        return alpha
    if concrete.ndim == 0:
        return float(concrete)
    return tuple(float(a) for a in concrete.reshape(-1))


def _resolve_soe_poles(
    alpha: Any,
    n_fit_samples: int,
    *,
    kernel: str,
    soe_poles: int,
    soe_t_max: float,
    soe_fit: str,
    soe_tol: float | None,
    soe_pole_candidates: Sequence[int],
    dtype: Any,
) -> tuple[int, dict[str, Any] | None]:
    _validate_soe_config(soe_poles, soe_t_max, soe_fit)
    if soe_tol is None:
        return int(soe_poles), None
    if soe_fit != "scaled_tail":
        raise ValueError("soe_tol requires soe_fit='scaled_tail'.")
    selection = select_soe_poles(
        alpha,
        n_fit_samples,
        kernel=kernel,
        tol=soe_tol,
        candidates=soe_pole_candidates,
        dtype=dtype,
    )
    if not selection.converged or selection.selected_poles is None:
        summary = ", ".join(
            f"poles={c.poles}:max_err={c.max_abs_error}"
            for c in selection.candidates
        )
        msg = (
            f"Requested soe_tol={selection.tolerance} for kernel={kernel!r} "
            f"was not met by candidates ({summary}); full-history fallback is "
            "disabled."
        )
        raise ValueError(msg)
    return int(selection.selected_poles), selection.to_dict()


def _normalize_window_steps(window_steps: int) -> int:
    if isinstance(window_steps, bool) or not isinstance(window_steps, Integral):
        raise ValueError("window_steps must be an integer.")
    return max(1, int(window_steps))


def _validate_dt(dt: float | None) -> None:
    if dt is None:
        raise ValueError(_DT_XOR_T_MSG)
    validate_positive_dt(dt)


def _validate_time_nodes(t: Any, n_expected: int) -> None:
    """Validate a non-uniform time-node array ``t`` of shape ``(n_expected,)``."""

    if t.ndim != 1:
        msg = "Expected a one-dimensional time-node array t."
        raise ValueError(msg)
    if t.shape[0] != n_expected:
        msg = (
            "Expected t to have one node per time sample "
            f"({n_expected}); got {t.shape[0]}."
        )
        raise ValueError(msg)

    validate_real_numeric_dtype(
        t.dtype, message="Expected real numeric time nodes t."
    )

    import numpy as np

    try:
        concrete = np.asarray(t)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return
        msg = "Expected real numeric time nodes t."
        raise ValueError(msg) from exc
    validate_real_numeric_dtype(
        concrete.dtype, message="Expected real numeric time nodes t."
    )
    if not np.all(np.isfinite(concrete)):
        msg = "Expected finite time nodes t."
        raise ValueError(msg)
    if concrete.shape[0] >= 2 and not np.all(concrete[1:] > concrete[:-1]):
        msg = "Expected strictly increasing time nodes t."
        raise ValueError(msg)


def _mean_spacing(t: Any) -> float:
    """Best-effort mean node spacing for the ``OperatorInfo.dt`` summary field."""

    jnp = get_jnp(_OPS_CTX)
    spacing = (
        jnp.mean(_time_difference(t[1:], t[:-1]))
        if t.shape[0] >= 2 else jnp.asarray(0.0)
    )
    try:
        return float(spacing)
    except (TypeError, ValueError):
        return float("nan")


def _caputo_nonuniform(increments: Any, t: Any, alpha: Any) -> Any:
    """Unscaled non-uniform Caputo L1 history sum ``W @ increments``."""

    jnp = get_jnp(_OPS_CTX)
    a = jnp.asarray(alpha)
    n = t.shape[0]
    a_minus = _time_difference(t[:, None], t[None, :-1])  # t_n - t_k
    a_plus = _time_difference(t[:, None], t[None, 1:])  # t_n - t_{k+1}
    spacing = _time_difference(t[1:], t[:-1])
    rows = jnp.arange(n)[:, None]
    cols = jnp.arange(n - 1)[None, :]
    mask = rows > cols  # increment k contributes to row n iff k < n
    integral, _, _ = _power_interval_moments(
        a_minus, a_plus, spacing, 1.0 - a, mask
    )
    weights = (1.0 - a) * integral / spacing
    inc_2d = jnp.reshape(increments, (n - 1, -1))
    out_2d = jnp.matmul(weights, inc_2d, precision="highest")
    return jnp.reshape(out_2d, (n, *increments.shape[1:]))


def _caputo_nonuniform_op(
    values: Any,
    t: Any,
    alpha: Any,
    *,
    history: HistoryMethod | str,
    soe_tol: float | None = None,
    return_info: bool,
) -> Any:
    """Non-uniform Caputo L1 operator path (scalar order, full history only)."""

    jnp = get_jnp(_OPS_CTX)
    t_arr = jnp.asarray(t)
    n_time = values.shape[0]
    _validate_time_nodes(t_arr, n_time)
    if HistoryMethod(history) is not HistoryMethod.FULL:
        raise NotImplementedError(_NONUNIFORM_HISTORY_MSG)
    if soe_tol is not None:
        raise ValueError("soe_tol is only valid when history='soe'.")
    if jnp.asarray(alpha).ndim > 0:
        raise NotImplementedError(_NONUNIFORM_VECTOR_MSG)

    if n_time == 1:
        weight_dtype = jnp.result_type(values.real.dtype, t_arr.dtype, alpha, float)
        out_dtype = (
            jnp.result_type(values.dtype, weight_dtype)
            if jnp.issubdtype(values.dtype, jnp.inexact)
            else weight_dtype
        )
        result = jnp.asarray(0.0, dtype=out_dtype) * values.astype(out_dtype)
    else:
        increments = values[1:] - values[:-1]
        history_sum = _caputo_nonuniform(increments, t_arr, alpha)
        weight_dtype = jnp.result_type(history_sum.real.dtype, alpha, float)
        alpha_typed = jnp.asarray(alpha, dtype=weight_dtype)
        result = history_sum * _rgamma1p(1.0 - alpha_typed)

    if not return_info:
        return result
    return OperatorResult(
        values=result,
        operator_info=_operator_info(
            family=OperatorFamily.CAPUTO,
            method="l1_nonuniform",
            alpha=alpha,
            dt=_mean_spacing(t_arr),
            n_steps=n_time,
            history=HistoryMethod.FULL,
            diagnostics={
                "grid": "nonuniform",
                "history": "full",
                "n_nodes": int(n_time),
            },
        ),
    )


def _validate_time_axis(values: Any) -> None:
    if values.ndim < 1:
        msg = "Expected samples with a leading time axis; got a scalar input."
        raise ValueError(msg)
    if values.shape[0] < 1:
        msg = "Expected at least one time sample."
        raise ValueError(msg)


def _history_method_label(family: OperatorFamily, history: HistoryMethod) -> str:
    if family is OperatorFamily.CAPUTO:
        return {
            HistoryMethod.FULL: "l1_full_history",
            HistoryMethod.FFT: "l1_fft",
            HistoryMethod.SHORT_MEMORY: "l1_short_memory",
            HistoryMethod.SOE: "l1_soe",
        }[history]
    if family is OperatorFamily.GRUNWALD_LETNIKOV:
        return {
            HistoryMethod.FULL: "full_history_convolution",
            HistoryMethod.FFT: "fft_convolution",
            HistoryMethod.SHORT_MEMORY: "short_memory_convolution",
            HistoryMethod.SOE: "soe_convolution",
        }[history]
    return {
        HistoryMethod.FULL: "grunwald_letnikov_discretisation",
        HistoryMethod.FFT: "grunwald_letnikov_discretisation_fft",
        HistoryMethod.SHORT_MEMORY: "grunwald_letnikov_discretisation_short_memory",
        HistoryMethod.SOE: "grunwald_letnikov_discretisation_soe",
    }[history]


def _operator_info(
    *,
    family: OperatorFamily,
    method: str,
    alpha: float,
    dt: float,
    n_steps: int,
    history: HistoryMethod | str = HistoryMethod.FULL,
    warnings: tuple[str, ...] = (),
    diagnostics: dict[str, Any] | None = None,
) -> OperatorInfo:
    history_method = HistoryMethod(history)
    return OperatorInfo(
        family=family,
        method=method,
        fractional_order=_normalize_order_field(alpha),
        dt=float(dt),
        n_steps=int(n_steps),
        history=history_method,
        diagnostics={**(diagnostics or {}), "history": str(history_method.value)},
        warnings=warnings,
    )
