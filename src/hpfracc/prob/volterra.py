"""Controlled Caputo/Volterra Levy FSDEs and L^alpha-audited SOE resolvent solvers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hpfracc._backend import (
    get_jax,
    get_jnp,
    is_tracer_conversion_error,
    validate_positive_dt,
    validate_real_numeric_dtype,
)
from hpfracc.config import current_provenance
from hpfracc.prob._pytree import (
    _export_pytree,
    _validate_finite_float,
    _validate_positive_int,
)
from hpfracc.prob.innovations import (
    InnovationSpec,
    validate_fractional_levy_admissibility,
)
from hpfracc.solvers import SimulationResult, SolverInfo
from hpfracc.solvers._uniform import _history_dot
from hpfracc.solvers._validation import _inputs_at, _validate_time_grid
from hpfracc.typing import PRNGKey, PyTree

_VOLTERRA_CTX = "hpfracc.prob.volterra fractional stochastic dynamics"
_VALID_BASES = ("cosine", "legendre")


def _maybe_concrete_float(value: Any) -> float | None:
    try:
        scalar = float(value)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            return None
        raise
    if not math.isfinite(scalar):
        raise ValueError(f"Expected finite scalar value, got {value!r}.")
    return scalar


def _schedule_series(
    spec: Any,
    ts: Any,
    *,
    name: str,
    dtype: Any,
    nonnegative: bool = True,
) -> Any:
    jnp = get_jnp(_VOLTERRA_CTX)
    n_time = int(ts.shape[0])
    if callable(spec):
        raw = jnp.asarray(spec(ts), dtype=dtype)
    else:
        raw = jnp.asarray(spec, dtype=dtype)

    if raw.ndim == 0:
        series = jnp.broadcast_to(raw, (n_time,))
    elif raw.ndim == 1 and raw.shape[0] == n_time:
        series = raw
    else:
        raise ValueError(
            f"Expected scalar, callable, or 1D schedule of length {n_time} for {name}; "
            f"got shape {raw.shape}."
        )

    if nonnegative:
        try:
            min_val = float(jnp.min(series))
        except (TypeError, ValueError) as exc:
            if not is_tracer_conversion_error(exc):
                raise
        else:
            if not math.isfinite(min_val) or min_val < 0.0:
                raise ValueError(
                    f"Expected finite non-negative {name} schedule, got min={min_val}."
                )
    return series


def _gl_backward_weights(order: Any, n_time: int, dtype: Any) -> Any:
    """Compute binomial GL weights w_0 = 1, w_j = w_{j-1} * (j - 1 - order) / j."""

    jax, jnp = get_jax(_VOLTERRA_CTX), get_jnp(_VOLTERRA_CTX)
    order_t = jnp.asarray(order, dtype=dtype)
    one_t = jnp.asarray(1.0, dtype=dtype)
    if n_time <= 1:
        return jnp.ones((n_time,), dtype=dtype)

    def scan_weight(prev_w: Any, j: Any) -> tuple[Any, Any]:
        j_t = j.astype(dtype)
        w_j = prev_w * ((j_t - one_t - order_t) / j_t)
        return w_j, w_j

    _, tail_weights = jax.lax.scan(scan_weight, one_t, jnp.arange(1, n_time))
    return jnp.concatenate([one_t[jnp.newaxis], tail_weights], axis=0)


def _rgamma_scalar(x: Any, dtype: Any) -> Any:
    jnp = get_jnp(_VOLTERRA_CTX)
    from jax import lax

    return jnp.exp(-lax.lgamma(jnp.asarray(x, dtype=dtype)))


@dataclass(frozen=True, slots=True)
class SmoothBasisSchedule:
    """Positive deterministic schedule ``exp(intercept + sum_k coeffs[k-1] B_k(u))``.

    Maps times ``t`` on ``[t_0, t_end]`` linearly onto ``u in [0, 1]`` with no
    redundant constant basis function so ``intercept`` directly sets the
    initial logarithmic baseline, matching Programme v6.0 Section 8.2.
    """

    intercept: Any
    coeffs: Any = ()
    basis: str = "cosine"

    def __post_init__(self) -> None:
        if self.basis not in _VALID_BASES:
            raise ValueError(
                f"Unknown basis {self.basis!r}; expected one of {_VALID_BASES}."
            )

    def __call__(self, ts: PyTree) -> Any:
        jnp = get_jnp(_VOLTERRA_CTX)
        times = jnp.asarray(ts)
        coeffs_arr = jnp.asarray(self.coeffs) if len(self.coeffs) > 0 else None
        work_dtype = jnp.result_type(
            times.dtype,
            self.intercept,
            *([] if coeffs_arr is None else [coeffs_arr.dtype]),
            float,
        )
        t_typed = jnp.asarray(times, dtype=work_dtype)
        exponent = jnp.broadcast_to(
            jnp.asarray(self.intercept, dtype=work_dtype), t_typed.shape
        )

        if coeffs_arr is None or coeffs_arr.size == 0:
            return jnp.exp(exponent)

        c = jnp.asarray(coeffs_arr, dtype=work_dtype).reshape((-1,))
        t0 = t_typed[0]
        span = t_typed[-1] - t0
        one = jnp.asarray(1.0, dtype=work_dtype)
        zero = jnp.asarray(0.0, dtype=work_dtype)
        safe_span = jnp.where(span > zero, span, one)
        u = jnp.where(span > zero, (t_typed - t0) / safe_span, zero)

        n_modes = int(c.shape[0])
        if self.basis == "cosine":
            ks = jnp.arange(1, n_modes + 1, dtype=work_dtype)
            basis_vals = jnp.cos(
                jnp.asarray(math.pi, dtype=work_dtype) * u[:, None] * ks[None, :]
            )
            return jnp.exp(exponent + jnp.sum(basis_vals * c[None, :], axis=-1))

        # Shifted Legendre polynomials P_1(2u - 1) .. P_p(2u - 1) without constant P_0.
        x = jnp.asarray(2.0, dtype=work_dtype) * u - one
        p_prev = jnp.ones_like(x)
        p_curr = x
        acc = c[0] * p_curr
        for k in range(2, n_modes + 1):
            p_next = ((2.0 * k - 1.0) * x * p_curr - (k - 1.0) * p_prev) / float(k)
            acc = acc + c[k - 1] * p_next
            p_prev, p_curr = p_curr, p_next
        return jnp.exp(exponent + acc)


@dataclass(frozen=True, slots=True)
class SOEErrorReport:
    """Kernel approximation audit in both ``L^1(0, T)`` and ``L^alpha(0, T)``."""

    horizon: float
    tail_index: float
    l1_error: float
    lalpha_error: float
    lalpha_norm: float
    relative_lalpha_error: float
    log_ratio_bound: float
    discrete_cell_lalpha_error: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Export concrete scalar audit metrics into a JSON-compatible dictionary."""

        return {
            "horizon": float(self.horizon),
            "tail_index": float(self.tail_index),
            "l1_error": float(self.l1_error),
            "lalpha_error": float(self.lalpha_error),
            "lalpha_norm": float(self.lalpha_norm),
            "relative_lalpha_error": float(self.relative_lalpha_error),
            "log_ratio_bound": _export_pytree(float(self.log_ratio_bound)),
            "discrete_cell_lalpha_error": None
            if self.discrete_cell_lalpha_error is None
            else float(self.discrete_cell_lalpha_error),
        }


@dataclass(frozen=True, slots=True)
class SOEResolvent:
    """Sum-of-exponentials representation of the fractional relaxation resolvent."""

    order: Any
    damping: Any
    rates: Any
    weights: Any
    q_min: float
    q_max: float
    n_modes: int

    def evaluate_kernel(self, ts: PyTree) -> Any:
        """Evaluate ``g_K(t) = sum_k weights[k] * exp(-rates[k] * t)``."""

        jnp = get_jnp(_VOLTERRA_CTX)
        t_arr = jnp.asarray(ts)
        work_dtype = jnp.result_type(t_arr.dtype, self.rates, self.weights, float)
        t_typed = jnp.asarray(t_arr, dtype=work_dtype)
        rates = jnp.asarray(self.rates, dtype=work_dtype)
        weights = jnp.asarray(self.weights, dtype=work_dtype)
        arg = -t_typed[..., jnp.newaxis] * rates
        return jnp.sum(weights * jnp.exp(arg), axis=-1)

    def evaluate_initial_propagator(self, ts: PyTree, initial_state: Any = 1.0) -> Any:
        """Evaluate ``m_K(t) = u_0 * [1 - damping * integral_0^t g_K(s) ds]``."""

        jnp = get_jnp(_VOLTERRA_CTX)
        t_arr = jnp.asarray(ts)
        work_dtype = jnp.result_type(
            t_arr.dtype, self.rates, self.weights, self.damping, float
        )
        t_typed = jnp.asarray(t_arr, dtype=work_dtype)
        rates = jnp.asarray(self.rates, dtype=work_dtype)
        weights = jnp.asarray(self.weights, dtype=work_dtype)
        lam = jnp.asarray(self.damping, dtype=work_dtype)
        qt = rates * t_typed[..., jnp.newaxis]
        # Avoid 0/0 cancellation when rate * t is small (and damping=0 branch).
        one_minus_exp_over_q = jnp.where(
            qt > 1e-6,
            -jnp.expm1(-qt) / jnp.where(rates > 0.0, rates, 1.0),
            t_typed[..., jnp.newaxis] * (1.0 - 0.5 * qt + (qt * qt) / 6.0),
        )
        integral_g = jnp.sum(weights * one_minus_exp_over_q, axis=-1)
        factor = jnp.asarray(1.0, dtype=work_dtype) - lam * integral_g
        u0 = jnp.asarray(
            initial_state, dtype=jnp.result_type(work_dtype, initial_state)
        )
        return u0 * factor[(...,) + (None,) * u0.ndim]

    def to_dict(self) -> dict[str, Any]:
        """Export concrete SOE quadrature configuration and nodes."""

        return {
            "order": float(self.order),
            "damping": float(self.damping),
            "q_min": float(self.q_min),
            "q_max": float(self.q_max),
            "n_modes": int(self.n_modes),
            "rates": _export_pytree(self.rates),
            "weights": _export_pytree(self.weights),
        }


def fit_soe_resolvent(
    order: Any,
    damping: Any,
    *,
    n_modes: int = 32,
    q_min: float = 1e-4,
    q_max: float = 1e4,
) -> SOEResolvent:
    """Build a log-midpoint SOE approximation to the fractional resolvent kernel.

    Approximates ``t**(order-1) E_{order,order}(-damping * t**order)`` using
    Programme v6.0 Section 11.1 positive quadrature weights over ``[q_min, q_max]``
    for ``0 < order < 1``, and emits an exact single-mode representation when
    ``order == 1``.
    """

    k_count = _validate_positive_int(n_modes, name="n_modes")
    q_lo = _validate_finite_float(q_min, name="q_min", positive=True)
    q_hi = _validate_finite_float(q_max, name="q_max", positive=True)
    if not q_lo < q_hi:
        raise ValueError(f"Expected q_min < q_max, got q_min={q_lo}, q_max={q_hi}.")

    order_f = _maybe_concrete_float(order)
    damp_f = _maybe_concrete_float(damping)
    if order_f is not None and not 0.0 < order_f <= 1.0:
        raise ValueError(f"Expected fractional order in (0, 1], got {order!r}.")
    if damp_f is not None and damp_f < 0.0:
        raise ValueError(f"Expected non-negative damping, got {damping!r}.")

    jnp = get_jnp(_VOLTERRA_CTX)
    work_dtype = jnp.result_type(order, damping, float)

    if order_f is not None and math.isclose(order_f, 1.0, rel_tol=0.0, abs_tol=1e-12):
        rates = jnp.asarray([damping], dtype=work_dtype)
        weights = jnp.ones((1,), dtype=work_dtype)
        return SOEResolvent(
            order=order,
            damping=damping,
            rates=rates,
            weights=weights,
            q_min=q_lo,
            q_max=q_hi,
            n_modes=1,
        )

    beta = jnp.asarray(order, dtype=work_dtype)
    lam = jnp.asarray(damping, dtype=work_dtype)
    log_lo = math.log(q_lo)
    log_hi = math.log(q_hi)
    du = (log_hi - log_lo) / float(k_count)
    midpoints = jnp.asarray(log_lo, dtype=work_dtype) + (
        jnp.arange(k_count, dtype=work_dtype) + jnp.asarray(0.5, dtype=work_dtype)
    ) * jnp.asarray(du, dtype=work_dtype)
    rates = jnp.exp(midpoints)
    q_beta = rates**beta
    sin_pi_beta = jnp.sin(jnp.asarray(math.pi, dtype=work_dtype) * beta)
    cos_pi_beta = jnp.cos(jnp.asarray(math.pi, dtype=work_dtype) * beta)
    denom = q_beta * q_beta + 2.0 * lam * q_beta * cos_pi_beta + lam * lam
    # d q = q du produces strictly positive modal weights W_k.
    weights = (
        (sin_pi_beta / jnp.asarray(math.pi, dtype=work_dtype))
        * (q_beta / denom)
        * (rates * jnp.asarray(du, dtype=work_dtype))
    )
    return SOEResolvent(
        order=order,
        damping=damping,
        rates=rates,
        weights=weights,
        q_min=q_lo,
        q_max=q_hi,
        n_modes=k_count,
    )


def resolvent_kernel_reference(ts: PyTree, *, order: Any, damping: Any) -> Any:
    """Evaluate exact ``g_{order, damping}(t)`` Mittag-Leffler resolvent kernel.

    Evaluates ``t**(order-1) E_{order,order}(-damping * t**order)``. For
    ``0 < order < 1`` and ``damping > 0``, integrates the strictly positive
    Laplace-spectral representation mapped onto ``phi in (0, pi * order)`` via
    angle substitution ``q^order = damping * sin(phi) / sin(pi * order - phi)``.
    This analytically removes the ``order -> 1`` Lorentzian peak and avoids
    large-argument Mittag-Leffler series cancellation. Handles ``order = 1``
    (``exp(-damping * t)``) and ``damping = 0`` (``t**(order-1) / Gamma(order)``)
    exactly. Requires strictly positive ``t > 0``.
    """

    import numpy as np

    order_f = _maybe_concrete_float(order)
    damp_f = _maybe_concrete_float(damping)
    if order_f is not None and not 0.0 < order_f <= 1.0:
        raise ValueError(f"Expected fractional order in (0, 1], got {order!r}.")
    if damp_f is not None and damp_f < 0.0:
        raise ValueError(f"Expected non-negative damping, got {damping!r}.")

    jnp = get_jnp(_VOLTERRA_CTX)
    t_arr = jnp.asarray(ts)
    validate_real_numeric_dtype(
        t_arr.dtype,
        message="Expected real time values for resolvent kernel evaluation.",
    )
    work_dtype = jnp.result_type(t_arr.dtype, order, damping, float)
    t_typed = jnp.asarray(t_arr, dtype=work_dtype)

    if order_f is not None and math.isclose(order_f, 1.0, rel_tol=0.0, abs_tol=1e-12):
        return jnp.exp(-jnp.asarray(damping, dtype=work_dtype) * t_typed)
    if damp_f is not None and damp_f == 0.0:
        beta_t = jnp.asarray(order, dtype=work_dtype)
        return (t_typed ** (beta_t - 1.0)) * _rgamma_scalar(beta_t, work_dtype)

    xi_np, wi_np = np.polynomial.legendre.leggauss(48)
    xi = jnp.asarray(xi_np, dtype=work_dtype)
    wi = jnp.asarray(wi_np, dtype=work_dtype)

    beta = jnp.asarray(order, dtype=work_dtype)
    lam = jnp.asarray(damping, dtype=work_dtype)
    inv_beta = jnp.asarray(1.0, dtype=work_dtype) / beta
    a = jnp.asarray(math.pi, dtype=work_dtype) * beta
    sin_a = jnp.sin(a)
    cos_a = jnp.cos(a)

    flat_t = t_typed.reshape((-1,))
    safe_lam = jnp.where(lam > 0.0, lam, jnp.asarray(1.0, dtype=work_dtype))
    z_q = (safe_lam**inv_beta) * flat_t
    u_hi = (jnp.asarray(55.0, dtype=work_dtype) / jnp.maximum(z_q, 1e-30)) ** beta
    phi_hi = jnp.minimum(
        a * jnp.asarray(1.0 - 1e-14, dtype=work_dtype),
        jnp.arctan2(u_hi * sin_a, jnp.asarray(1.0, dtype=work_dtype) + u_hi * cos_a),
    )
    phi_mid = jnp.minimum(jnp.asarray(0.5, dtype=work_dtype) * a, phi_hi)
    phi_lo = jnp.maximum(
        jnp.asarray(1e-15, dtype=work_dtype),
        jnp.minimum(
            jnp.asarray(1e-5, dtype=work_dtype) * phi_mid,
            (jnp.asarray(1e-16, dtype=work_dtype) ** (beta / (beta + 1.0))) * phi_mid,
        ),
    )

    def integrate_phi_log_panel(lo: Any, hi: Any) -> Any:
        half = jnp.asarray(0.5, dtype=work_dtype)
        s = half * (hi - lo)[:, None] * xi[None, :] + half * (hi + lo)[:, None]
        w = half * (hi - lo)[:, None] * wi[None, :]
        phi = jnp.exp(s)
        u = jnp.sin(phi) / jnp.maximum(jnp.sin(a - phi), 1e-30)
        q = (safe_lam * u) ** inv_beta
        return jnp.sum(w * phi * (u**inv_beta) * jnp.exp(-q * flat_t[:, None]), axis=-1)

    def integrate_psi_log_panel(lo: Any, hi: Any) -> Any:
        half = jnp.asarray(0.5, dtype=work_dtype)
        s = half * (hi - lo)[:, None] * xi[None, :] + half * (hi + lo)[:, None]
        w = half * (hi - lo)[:, None] * wi[None, :]
        psi = jnp.exp(s)
        phi = a - psi
        u = jnp.sin(phi) / jnp.maximum(jnp.sin(psi), 1e-30)
        q = (safe_lam * u) ** inv_beta
        return jnp.sum(w * psi * (u**inv_beta) * jnp.exp(-q * flat_t[:, None]), axis=-1)

    log_phi_lo = jnp.log(phi_lo)
    log_phi_mid = jnp.log(jnp.maximum(phi_mid, phi_lo))
    log_phi_half = 0.5 * (log_phi_lo + log_phi_mid)

    psi_lo = jnp.maximum(jnp.asarray(1e-14, dtype=work_dtype), a - phi_hi)
    psi_hi = jnp.maximum(psi_lo, a - phi_mid)
    log_psi_lo = jnp.log(psi_lo)
    log_psi_hi = jnp.log(psi_hi)
    log_psi_half = 0.5 * (log_psi_lo + log_psi_hi)

    total = (
        integrate_phi_log_panel(log_phi_lo, log_phi_half)
        + integrate_phi_log_panel(log_phi_half, log_phi_mid)
        + integrate_psi_log_panel(log_psi_lo, log_psi_half)
        + integrate_psi_log_panel(log_psi_half, log_psi_hi)
    )
    spectral_vals = (
        jnp.asarray(1.0 / math.pi, dtype=work_dtype)
        * inv_beta
        * (safe_lam ** (inv_beta - jnp.asarray(1.0, dtype=work_dtype)))
        * total
    )
    zero_damp_vals = (
        flat_t ** (beta - jnp.asarray(1.0, dtype=work_dtype))
    ) * _rgamma_scalar(beta, work_dtype)
    combined = jnp.where(lam > 0.0, spectral_vals, zero_damp_vals)
    return combined.reshape(t_typed.shape)


def soe_resolvent_lalpha_error(
    resolvent: SOEResolvent,
    *,
    horizon: float,
    tail_index: float = 2.0,
    dt: float | None = None,
    n_quad: int = 128,
) -> SOEErrorReport:
    """Measure exact ``L^1(0, T)`` and ``L^alpha(0, T)`` errors for an SOE resolvent.

    Uses singularity-graded Gauss-Legendre quadrature (``t = T * u**6``) to
    resolve the weak near-zero power-law kernel singularity under the admissible
    condition ``order > 1 - 1 / tail_index``. When ``dt`` is given, also audits
    the piecewise-constant cell-averaged kernel induced by exponential-Euler
    stochastic stepping.
    """

    import numpy as np

    T = _validate_finite_float(horizon, name="horizon", positive=True)
    alpha_f = _validate_finite_float(tail_index, name="tail_index", positive=True)
    validate_fractional_levy_admissibility(resolvent.order, alpha_f)
    quad_n = _validate_positive_int(n_quad, name="n_quad")
    if dt is not None:
        validate_positive_dt(dt)

    jnp = get_jnp(_VOLTERRA_CTX)
    work_dtype = jnp.result_type(resolvent.rates, resolvent.weights, float)
    xi_np, wi_np = np.polynomial.legendre.leggauss(quad_n)
    u = jnp.asarray(0.5 * (xi_np + 1.0), dtype=work_dtype)
    du = jnp.asarray(0.5 * wi_np, dtype=work_dtype)

    # Singularity-graded change of variable t = T * u^6 gives dt = 6 T u^5 du,
    # keeping integrand smooth near t=0 even for tail_index*(order-1) > -1.
    power = 6.0
    ts = jnp.asarray(T, dtype=work_dtype) * (u**power)
    weights_t = jnp.asarray(power * T, dtype=work_dtype) * (u ** (power - 1.0)) * du

    g_ref = resolvent_kernel_reference(
        ts, order=resolvent.order, damping=resolvent.damping
    )
    g_soe = resolvent.evaluate_kernel(ts)
    abs_err = jnp.abs(g_ref - g_soe)

    l1_err = float(jnp.sum(weights_t * abs_err))
    alpha_t = jnp.asarray(alpha_f, dtype=work_dtype)
    lalpha_norm = float(
        jnp.sum(weights_t * (jnp.abs(g_ref) ** alpha_t)) ** (1.0 / alpha_f)
    )
    lalpha_err = float(jnp.sum(weights_t * (abs_err**alpha_t)) ** (1.0 / alpha_f))
    rel_err = lalpha_err / lalpha_norm if lalpha_norm > 0.0 else math.inf
    log_bound = -math.log(1.0 - rel_err) if rel_err < 1.0 else math.inf

    cell_err: float | None = None
    if dt is not None:
        h = float(dt)
        n_bins = max(1, int(math.ceil(T / h)))
        rates = jnp.asarray(resolvent.rates, dtype=work_dtype)
        soe_weights = jnp.asarray(resolvent.weights, dtype=work_dtype)
        qh = rates * jnp.asarray(h, dtype=work_dtype)
        cell_factor = jnp.where(
            qh > 1e-6,
            -jnp.expm1(-qh) / jnp.where(qh > 0.0, qh, 1.0),
            1.0 - 0.5 * qh + (qh * qh) / 6.0,
        )
        m_idx = jnp.arange(n_bins, dtype=work_dtype)
        bin_vals = jnp.sum(
            soe_weights[None, :]
            * cell_factor[None, :]
            * jnp.exp(
                -rates[None, :] * (m_idx[:, None] * jnp.asarray(h, dtype=work_dtype))
            ),
            axis=-1,
        )
        # Piecewise constant G_h(t) = bin_vals[floor(t / h)] for lag (t - s).
        bin_index = jnp.minimum(
            jnp.floor(ts / jnp.asarray(h, dtype=work_dtype)).astype(jnp.int32),
            n_bins - 1,
        )
        g_cell = jnp.take(bin_vals, bin_index, axis=0)
        cell_err = float(
            jnp.sum(weights_t * (jnp.abs(g_ref - g_cell) ** alpha_t)) ** (1.0 / alpha_f)
        )

    return SOEErrorReport(
        horizon=T,
        tail_index=alpha_f,
        l1_error=l1_err,
        lalpha_error=lalpha_err,
        lalpha_norm=lalpha_norm,
        relative_lalpha_error=rel_err,
        log_ratio_bound=log_bound,
        discrete_cell_lalpha_error=cell_err,
    )


def simulate_volterra_fsde(
    *,
    ts: PyTree,
    dt: float,
    order: Any,
    damping: Any,
    forcing_scale: Any,
    initial_state: PyTree = 0.0,
    innovation: InnovationSpec | None = None,
    rng_key: PRNGKey | None = None,
    increments: PyTree | None = None,
) -> SimulationResult:
    """Solve the finite-start Volterra/Caputo-Levy FSDE with ``O(N^2)`` weights.

    Integrates ``D_C^beta X(t) = -lambda(t) X(t) + sigma(t) dL_alpha(t)/dt``,
    ``X(0) = initial_state`` on uniform grid ``ts`` via exact Caputo/Grunwald-
    Letnikov backward Euler:

    ``x_n = (x_0 sum_{j=0}^n w_j - sum_{j=1}^n w_j x_{n-j} + noise_n) / denom_n``
    with ``noise_n = sigma_n h**(beta-1) dL_n`` and ``denom_n = 1 + lambda_n h**beta``.

    Enforces local ``L^alpha`` integrability ``order > 1 - 1 / tail_index`` when
    stochastic forcing is active, and supports scalar, time-series array,
    :class:`SmoothBasisSchedule`, or callable schedules for ``damping`` and
    ``forcing_scale``.
    """

    validate_positive_dt(dt)
    innov = InnovationSpec("gaussian") if innovation is None else innovation
    validate_fractional_levy_admissibility(order, innov.effective_tail_index())

    jax, jnp = get_jax(_VOLTERRA_CTX), get_jnp(_VOLTERRA_CTX)
    times = jnp.asarray(ts)
    _validate_time_grid(times, dt)
    n_time = int(times.shape[0])

    x0_raw = jnp.asarray(initial_state)
    validate_real_numeric_dtype(
        x0_raw.dtype, message="Expected real numeric initial_state for Volterra FSDE."
    )
    lam_probe = jnp.asarray(damping(times) if callable(damping) else damping)
    sig_probe = jnp.asarray(
        forcing_scale(times) if callable(forcing_scale) else forcing_scale
    )
    work_dtype = jnp.result_type(
        x0_raw.dtype, lam_probe.dtype, sig_probe.dtype, times.dtype, order, float
    )
    if jnp.issubdtype(work_dtype, jnp.integer):
        work_dtype = jnp.dtype(float)

    x0 = jnp.asarray(x0_raw, dtype=work_dtype)
    lam_seq = _schedule_series(
        damping, times, name="damping", dtype=work_dtype, nonnegative=True
    )
    sig_seq = _schedule_series(
        forcing_scale, times, name="forcing_scale", dtype=work_dtype, nonnegative=True
    )

    if increments is not None:
        inc_arr = jnp.asarray(increments, dtype=work_dtype)
        expected_shape = (n_time - 1, *x0.shape)
        if inc_arr.shape != expected_shape:
            raise ValueError(
                f"Expected increments shape {expected_shape}, got {inc_arr.shape}."
            )
    elif rng_key is not None:
        inc_arr = innov.sample_increments(
            rng_key, (max(0, n_time - 1), *x0.shape), dt, dtype=work_dtype
        )
    else:
        sig_max = _maybe_concrete_float(jnp.max(sig_seq)) if n_time > 0 else 0.0
        if sig_max is not None and sig_max == 0.0:
            inc_arr = jnp.zeros((max(0, n_time - 1), *x0.shape), dtype=work_dtype)
        else:
            raise ValueError(
                "rng_key or increments must be provided when "
                "forcing_scale can be nonzero."
            )

    if n_time == 1:
        traj = x0[jnp.newaxis, ...]
    else:
        beta_t = jnp.asarray(order, dtype=work_dtype)
        h_t = jnp.asarray(float(dt), dtype=work_dtype)
        h_beta = h_t**beta_t
        h_beta_m1 = h_t ** (beta_t - jnp.asarray(1.0, dtype=work_dtype))

        weights = _gl_backward_weights(beta_t, n_time, work_dtype)
        prefix_sum = jnp.cumsum(weights)
        indices = jnp.arange(n_time)
        history0 = jnp.zeros((n_time, *x0.shape), dtype=work_dtype).at[0].set(x0)

        def step_fn(history: Any, step: Any) -> tuple[Any, Any]:
            valid = indices < step
            lags = jnp.where(valid, step - indices, 0)
            w_lag = jnp.where(
                valid,
                jnp.take(weights, lags, axis=0),
                jnp.asarray(0.0, dtype=work_dtype),
            )
            hist_term = _history_dot(w_lag, history)
            w_init = prefix_sum[step]
            noise_term = sig_seq[step] * h_beta_m1 * inc_arr[step - 1]
            denom = jnp.asarray(1.0, dtype=work_dtype) + lam_seq[step] * h_beta
            x_next = (x0 * w_init - hist_term + noise_term) / denom
            return history.at[step].set(x_next), x_next

        _, tail = jax.lax.scan(step_fn, history0, jnp.arange(1, n_time))
        traj = jnp.concatenate([x0[jnp.newaxis, ...], tail], axis=0)

    order_meta = _maybe_concrete_float(order)
    info = SolverInfo(
        name="volterra_caputo_levy",
        method="caputo_gl_backward_euler",
        fractional_order=order_meta,
        step_size=float(dt),
        n_steps=max(0, n_time - 1),
        diagnostics={
            "history": "full",
            "grid": "uniform",
            "innovation": innov.to_dict(),
        },
        warnings=(
            "O(N^2) finite-start Volterra/Caputo reference trajectory; stationary "
            "resolvent formulas do not replace time-varying Volterra evolution.",
        ),
    )
    return SimulationResult(
        ts=times,
        latent_state=traj,
        solver_info=info,
        metadata=current_provenance(
            config={
                "solver": "volterra_caputo_levy",
                "dt": float(dt),
                "n_time": n_time,
                "innovation": innov.to_dict(),
            }
        ),
    )


def simulate_soe_resolvent_fsde(
    *,
    ts: PyTree,
    dt: float,
    resolvent: SOEResolvent,
    forcing_scale: Any,
    initial_state: PyTree = 0.0,
    innovation: InnovationSpec | None = None,
    rng_key: PRNGKey | None = None,
    increments: PyTree | None = None,
    nonlinear_drift: Callable[[Any, Any, PyTree], Any] | None = None,
    params: PyTree = None,
    inputs: PyTree | None = None,
) -> SimulationResult:
    """Solve linear/semilinear Caputo-Levy FSDE via ``O(NK)`` SOE exponential Euler.

    Propagates ``K`` Markovian modal states ``z_k`` using shared stochastic
    increments ``dL_n`` per time step (Programme v6.0 Section 11):

    ``z_{k,n+1} = exp(-q_k h) z_{k,n} + b_k f(t_n, U_n, params) + pulse_{k,n}``,
    where ``pulse_{k,n} = (b_k / h) sigma_n dL_n`` and
    ``U_{n+1} = m_K(t_{n+1}) + sum_k W_k z_{k,n+1}``.
    """

    validate_positive_dt(dt)
    innov = InnovationSpec("gaussian") if innovation is None else innovation
    validate_fractional_levy_admissibility(
        resolvent.order, innov.effective_tail_index()
    )

    jax, jnp = get_jax(_VOLTERRA_CTX), get_jnp(_VOLTERRA_CTX)
    times = jnp.asarray(ts)
    _validate_time_grid(times, dt)
    n_time = int(times.shape[0])

    x0_raw = jnp.asarray(initial_state)
    validate_real_numeric_dtype(
        x0_raw.dtype,
        message="Expected real numeric initial_state for SOE resolvent FSDE.",
    )
    sig_probe = jnp.asarray(
        forcing_scale(times) if callable(forcing_scale) else forcing_scale
    )
    work_dtype = jnp.result_type(
        x0_raw.dtype,
        sig_probe.dtype,
        times.dtype,
        resolvent.rates,
        resolvent.weights,
        float,
    )
    if jnp.issubdtype(work_dtype, jnp.integer):
        work_dtype = jnp.dtype(float)

    x0 = jnp.asarray(x0_raw, dtype=work_dtype)
    sig_seq = _schedule_series(
        forcing_scale, times, name="forcing_scale", dtype=work_dtype, nonnegative=True
    )

    if increments is not None:
        inc_arr = jnp.asarray(increments, dtype=work_dtype)
        expected_shape = (n_time - 1, *x0.shape)
        if inc_arr.shape != expected_shape:
            raise ValueError(
                f"Expected increments shape {expected_shape}, got {inc_arr.shape}."
            )
    elif rng_key is not None:
        inc_arr = innov.sample_increments(
            rng_key, (max(0, n_time - 1), *x0.shape), dt, dtype=work_dtype
        )
    else:
        sig_max = _maybe_concrete_float(jnp.max(sig_seq)) if n_time > 0 else 0.0
        if sig_max is not None and sig_max == 0.0:
            inc_arr = jnp.zeros((max(0, n_time - 1), *x0.shape), dtype=work_dtype)
        else:
            raise ValueError(
                "rng_key or increments must be provided when "
                "forcing_scale can be nonzero."
            )

    if n_time == 1:
        traj = x0[jnp.newaxis, ...]
    else:
        rates = jnp.asarray(resolvent.rates, dtype=work_dtype)
        soe_weights = jnp.asarray(resolvent.weights, dtype=work_dtype)
        h_t = jnp.asarray(float(dt), dtype=work_dtype)
        qh = rates * h_t
        decay = jnp.exp(-qh)
        b_k = jnp.where(
            qh > 1e-6,
            -jnp.expm1(-qh) / jnp.where(rates > 0.0, rates, 1.0),
            h_t * (1.0 - 0.5 * qh + (qh * qh) / 6.0),
        )
        c_k = b_k / h_t

        m_vals = jnp.asarray(
            resolvent.evaluate_initial_propagator(times, x0), dtype=work_dtype
        )
        k_axis_expand = (slice(None),) + (None,) * x0.ndim
        decay_b = decay[k_axis_expand]
        b_b = b_k[k_axis_expand]
        c_b = c_k[k_axis_expand]
        w_b = soe_weights[k_axis_expand]
        z0 = jnp.zeros((int(rates.shape[0]), *x0.shape), dtype=work_dtype)

        def step_fn(carry: tuple[Any, Any], step: Any) -> tuple[tuple[Any, Any], Any]:
            z_modes, u_curr = carry
            drift_val = jnp.zeros_like(u_curr)
            if nonlinear_drift is not None:
                step_inp = _inputs_at(inputs, step - 1, n_time)
                if step_inp is None:
                    drift_val = jnp.asarray(
                        nonlinear_drift(times[step - 1], u_curr, params),
                        dtype=work_dtype,
                    )
                else:
                    drift_val = jnp.asarray(
                        nonlinear_drift(
                            times[step - 1], u_curr, params, inputs=step_inp
                        ),
                        dtype=work_dtype,
                    )
            noise_pulse = sig_seq[step] * inc_arr[step - 1]
            z_next = (
                decay_b * z_modes
                + b_b * drift_val[None, ...]
                + c_b * noise_pulse[None, ...]
            )
            u_next = m_vals[step] + jnp.sum(w_b * z_next, axis=0)
            return (z_next, u_next), u_next

        _, tail = jax.lax.scan(step_fn, (z0, x0), jnp.arange(1, n_time))
        traj = jnp.concatenate([x0[jnp.newaxis, ...], tail], axis=0)

    order_meta = _maybe_concrete_float(resolvent.order)
    info = SolverInfo(
        name="soe_resolvent_exponential_euler",
        method="soe_exponential_euler",
        fractional_order=order_meta,
        step_size=float(dt),
        n_steps=max(0, n_time - 1),
        diagnostics={
            "history": "soe",
            "n_modes": int(resolvent.n_modes),
            "q_min": float(resolvent.q_min),
            "q_max": float(resolvent.q_max),
            "shared_driver": True,
            "innovation": innov.to_dict(),
        },
        warnings=(
            "O(NK) SOE exponential-Euler approximation with shared per-step Levy "
            "increments; audit kernel error in L^alpha via soe_resolvent_lalpha_error.",
        ),
    )
    return SimulationResult(
        ts=times,
        latent_state=traj,
        solver_info=info,
        metadata=current_provenance(
            config={
                "solver": "soe_resolvent_exponential_euler",
                "dt": float(dt),
                "n_time": n_time,
                "n_modes": int(resolvent.n_modes),
                "innovation": innov.to_dict(),
            }
        ),
    )
