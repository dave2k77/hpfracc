"""A-posteriori adaptive-step Caputo predictor-corrector solver."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_real_numeric_dtype
from hpfracc.solvers._nonuniform import _resolve_nonuniform_weight_fn
from hpfracc.solvers._uniform import _history_dot
from hpfracc.solvers._validation import (
    _diagnostic_value,
    _maybe_concrete_bool,
    _validate_increasing_grid,
    _validate_scalar_order,
)
from hpfracc.solvers.base import SimulationResult, SolverInfo
from hpfracc.typing import DynamicsFn, PyTree

_SOLVER_CTX = "hpfracc.solvers numerical solvers"


def _validate_positive_float(
    value: Any, name: str, *, allow_none: bool = False
) -> None:
    if value is None:
        if allow_none:
            return
        msg = f"Expected finite positive {name}, got {value}."
        raise ValueError(msg)
    if isinstance(value, (bool, complex, str, bytes)):
        msg = f"Expected finite positive {name}, got {value}."
        raise ValueError(msg)
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        validate_real_numeric_dtype(
            dtype, message=f"Expected finite positive {name}, got {value}."
        )
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        msg = f"Expected finite positive {name}, got {value}."
        raise ValueError(msg) from exc
    if not isfinite(numeric) or not numeric > 0.0:
        msg = f"Expected finite positive {name}, got {value}."
        raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class AdaptivePredictorCorrector:
    """Configuration for the **a-posteriori adaptive-step** Caputo PECE solver.

    This grows/shrinks steps using a **step-doubling indicator** -- one step of
    ``h`` versus two of ``h/2`` -- scaled by ``rtol``/``atol``. Its Richardson-like
    normalization is heuristic, not a calibrated bound for the retained coarse
    step: the quadratic-forcing first-panel audit demonstrates underestimation.
    Both trials reuse older history, whose common error is invisible to their
    difference. See ``docs/validation/adaptive-calibration.md`` for the independent
    identities, tolerance sweeps, and limits of this provisional controller.

    ``error_estimator="subdivision"`` is an experimental opt-in safeguard. It
    compares one full step, two half steps, and four quarter steps using the
    maximum componentwise normalized pair discrepancy, without Richardson
    rescaling.

    The integration runs as a fixed-length ``jax.lax.scan`` of ``max_steps``
    masked iterations so the compiled graph and reverse-mode autodiff stay
    bounded. Gradients flow through solution values on the frozen realized mesh.
    """

    order: float
    rtol: float = 1e-4
    atol: float = 1e-6
    max_steps: int = 4096
    first_step: float | None = None
    safety: float = 0.9
    min_factor: float = 0.2
    max_factor: float = 5.0
    error_estimator: str = "step_doubling"

    def __post_init__(self) -> None:
        _validate_scalar_order(self.order)
        if self.error_estimator not in ("step_doubling", "subdivision"):
            msg = f"Unknown error_estimator: {self.error_estimator!r}."
            raise ValueError(msg)
        for name in ("rtol", "atol", "safety", "min_factor", "max_factor"):
            _validate_positive_float(getattr(self, name), name)
        _validate_positive_float(self.first_step, "first_step", allow_none=True)
        if (
            isinstance(self.max_steps, bool)
            or not isinstance(self.max_steps, Integral)
            or int(self.max_steps) < 2
        ):
            msg = f"Expected max_steps >= 2, got {self.max_steps}."
            raise ValueError(msg)
        if not 0.0 < float(self.safety) <= 1.0:
            msg = f"Expected safety in (0, 1], got {self.safety}."
            raise ValueError(msg)
        if not 0.0 < float(self.min_factor) < 1.0 < float(self.max_factor):
            msg = (
                "Expected min_factor < 1 < max_factor, got "
                f"min_factor={self.min_factor}, max_factor={self.max_factor}."
            )
            raise ValueError(msg)


def _adaptive_pc_at(
    *,
    model: DynamicsFn,
    y0: PyTree,
    t_target: Any,
    step: Any,
    times_eff: PyTree,
    f_hist_eff: PyTree,
    indices: PyTree,
    alpha: Any,
    dtype: Any,
    params: PyTree,
    rng_key: PyTree | None,
    inputs: PyTree | None,
    n_eval: int = 0,
) -> PyTree:
    """One full PECE step targeting ``t_target`` placed at index ``step``."""

    del n_eval
    weight_fn = _resolve_nonuniform_weight_fn()
    predictor_weights, corrector_weights, diagonal = weight_fn(
        step, times_eff, indices, alpha, dtype
    )
    predicted = y0 + _history_dot(predictor_weights, f_hist_eff)
    predicted_f = model(
        t_target,
        predicted,
        params,
        rng_key=rng_key,
        inputs=inputs,
    )
    return y0 + _history_dot(corrector_weights, f_hist_eff) + diagonal * predicted_f


def _simulate_adaptive(
    *,
    model: DynamicsFn,
    ts: PyTree,
    solver: AdaptivePredictorCorrector,
    initial_state: PyTree,
    params: PyTree,
    rng_key: PyTree | None = None,
    inputs: PyTree | None = None,
) -> SimulationResult:
    jax = get_jax(_SOLVER_CTX)
    jnp = get_jnp(_SOLVER_CTX)
    times_in = jnp.asarray(ts)
    _validate_increasing_grid(times_in)
    y0 = jnp.asarray(initial_state)
    # Mesh positions and the controller share a floating dtype throughout scan.
    time_dtype = jnp.result_type(times_in.dtype, y0.real.dtype, float)
    requested_t_end = times_in[-1]
    bounds_exact = jnp.asarray(True)
    if jnp.issubdtype(times_in.dtype, jnp.integer):
        original_bounds = jnp.stack([times_in[0], times_in[-1]])
        floating_bounds = original_bounds.astype(time_dtype)
        bounds_exact = jnp.all(
            floating_bounds.astype(times_in.dtype) == original_bounds
        )
        integer_info = jnp.iinfo(times_in.dtype)
        if integer_info.bits > jnp.finfo(time_dtype).nmant + 1:
            maximum = jnp.asarray(integer_info.max, dtype=times_in.dtype)
            bounds_exact = bounds_exact & jnp.all(original_bounds != maximum)
    times_in = times_in.astype(time_dtype)
    alpha = _validate_scalar_order(solver.order)
    t0 = times_in[0]
    t_end = times_in[-1]
    span = t_end - t0

    max_steps = int(solver.max_steps)
    subdivision = solver.error_estimator == "subdivision"
    buf_len = max_steps + (4 if subdivision else 2)
    ctrl_dtype = time_dtype
    rtol = jnp.asarray(solver.rtol, dtype=ctrl_dtype)
    atol = jnp.asarray(solver.atol, dtype=rtol.dtype)
    safety = jnp.asarray(solver.safety, dtype=rtol.dtype)
    min_factor = jnp.asarray(solver.min_factor, dtype=rtol.dtype)
    max_factor = jnp.asarray(solver.max_factor, dtype=rtol.dtype)
    order_q = jnp.asarray(1.0 + alpha, dtype=ctrl_dtype)
    richardson = 2.0**order_q - 1.0

    if solver.first_step is None:
        h0 = jnp.asarray(0.01, dtype=rtol.dtype) * span
    else:
        h0 = jnp.asarray(solver.first_step, dtype=rtol.dtype)
    h0 = jnp.minimum(h0, span)
    h_min = jnp.asarray(1e-12, dtype=rtol.dtype) * jnp.abs(span)

    f0 = jnp.asarray(model(t0, y0, params, rng_key=rng_key, inputs=inputs))
    # A lower-precision dynamics result must not narrow the stored state.
    dtype = jnp.result_type(y0.dtype, f0.dtype, float)
    node_times0 = jnp.zeros((buf_len,), dtype=times_in.dtype).at[0].set(t0)
    y_hist0 = jnp.zeros((buf_len, *y0.shape), dtype=dtype).at[0].set(
        jnp.asarray(y0, dtype=dtype)
    )
    f_hist0 = jnp.zeros((buf_len, *y0.shape), dtype=dtype).at[0].set(
        jnp.asarray(f0, dtype=dtype)
    )
    indices = jnp.arange(buf_len)

    def weighted_error(y_big: PyTree, y_small: PyTree) -> Any:
        err = jnp.abs(y_big - y_small) / richardson
        scale = atol + rtol * jnp.maximum(jnp.abs(y_big), jnp.abs(y_small))
        normalized = jnp.sqrt(jnp.mean((err / scale) ** 2))
        valid_scale = jnp.all(jnp.isfinite(scale) & (scale > 0))
        return jnp.where(valid_scale, normalized, jnp.inf)

    def attempt(carry: Any) -> Any:
        (
            n_acc,
            t_cur,
            h,
            node_times,
            y_hist,
            f_hist,
            n_rej,
            done,
            nonfinite,
            underflow,
        ) = carry
        sg = jax.lax.stop_gradient
        t_cur_f = sg(t_cur)
        h_f = sg(h)
        t_trial = jnp.minimum(t_cur_f + h_f, t_end)
        h_act = t_trial - t_cur_f
        t_mid = t_cur_f + 0.5 * h_act
        resolved = (t_cur_f < t_mid) & (t_mid < t_trial)
        m = n_acc

        times_big = node_times.at[m + 1].set(t_trial)
        y_big = _adaptive_pc_at(
            model=model,
            y0=y0,
            t_target=t_trial,
            step=m + 1,
            times_eff=sg(times_big),
            f_hist_eff=f_hist,
            indices=indices,
            alpha=alpha,
            dtype=dtype,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
        times_mid = node_times.at[m + 1].set(t_mid)
        y_mid = _adaptive_pc_at(
            model=model,
            y0=y0,
            t_target=t_mid,
            step=m + 1,
            times_eff=sg(times_mid),
            f_hist_eff=f_hist,
            indices=indices,
            alpha=alpha,
            dtype=dtype,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
        f_mid = model(t_mid, y_mid, params, rng_key=rng_key, inputs=inputs)
        times_small = node_times.at[m + 1].set(t_mid).at[m + 2].set(t_trial)
        f_hist_small = f_hist.at[m + 1].set(jnp.asarray(f_mid, dtype=dtype))
        y_small = _adaptive_pc_at(
            model=model,
            y0=y0,
            t_target=t_trial,
            step=m + 2,
            times_eff=sg(times_small),
            f_hist_eff=f_hist_small,
            indices=indices,
            alpha=alpha,
            dtype=dtype,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )

        quarter_finite = jnp.asarray(True)
        if subdivision:
            quarter_times, quarter_history = node_times, f_hist
            previous_target = t_cur_f
            for part in range(1, 5):
                target = t_trial if part == 4 else t_cur_f + (part / 4) * h_act
                resolved = resolved & (previous_target < target)
                quarter_times = quarter_times.at[m + part].set(target)
                quarter_value = _adaptive_pc_at(
                    model=model,
                    y0=y0,
                    t_target=target,
                    step=m + part,
                    times_eff=sg(quarter_times),
                    f_hist_eff=quarter_history,
                    indices=indices,
                    alpha=alpha,
                    dtype=dtype,
                    params=params,
                    rng_key=rng_key,
                    inputs=inputs,
                )
                quarter_f = model(
                    target,
                    quarter_value,
                    params,
                    rng_key=rng_key,
                    inputs=inputs,
                )
                quarter_finite = (
                    quarter_finite
                    & jnp.all(jnp.isfinite(quarter_value))
                    & jnp.all(jnp.isfinite(quarter_f))
                )
                quarter_history = quarter_history.at[m + part].set(
                    jnp.asarray(quarter_f, dtype=dtype)
                )
                previous_target = target
            difference = jnp.maximum(
                jnp.abs(y_big - y_small),
                jnp.maximum(
                    jnp.abs(y_big - quarter_value),
                    jnp.abs(y_small - quarter_value),
                ),
            )
            scale = atol + rtol * jnp.maximum(
                jnp.maximum(jnp.abs(y_big), jnp.abs(y_small)),
                jnp.abs(quarter_value),
            )
            valid_scale = jnp.all(jnp.isfinite(scale) & (scale > 0))
            err = sg(jnp.where(valid_scale, jnp.max(difference / scale), jnp.inf))
        else:
            err = sg(weighted_error(y_big, y_small))
        reached = t_trial >= t_end

        idx = m + 1
        new_f = model(t_trial, y_big, params, rng_key=rng_key, inputs=inputs)
        finite = (
            jnp.all(jnp.isfinite(y_big))
            & jnp.all(jnp.isfinite(y_mid))
            & jnp.all(jnp.isfinite(y_small))
            & jnp.all(jnp.isfinite(f_mid))
            & jnp.all(jnp.isfinite(new_f))
            & jnp.isfinite(err)
            & quarter_finite
        )
        nonfinite = nonfinite | (resolved & ~finite)
        underflow = (
            underflow | ~resolved | (finite & (err > 1.0) & (h_act <= h_min))
        )
        accept = resolved & finite & (err <= 1.0)
        node_times = node_times.at[idx].set(
            jnp.where(accept, t_trial, node_times[idx])
        )
        y_hist = y_hist.at[idx].set(
            jnp.where(accept, jnp.asarray(y_big, dtype=dtype), y_hist[idx])
        )
        f_hist = f_hist.at[idx].set(
            jnp.where(accept, jnp.asarray(new_f, dtype=dtype), f_hist[idx])
        )
        n_acc = n_acc + jnp.where(accept, 1, 0)
        n_rej = n_rej + jnp.where(accept, 0, 1)
        t_cur = jnp.where(accept, t_trial, t_cur)
        done = done | (accept & reached)

        safe_err = jnp.maximum(err, 1e-16)
        if subdivision:
            proposal = jnp.where(err > 1, 0.5, jnp.where(err < 0.25, 2.0, 1.0))
            factor = jnp.clip(safety * proposal, min_factor, max_factor)
        else:
            factor = jnp.clip(
                safety * safe_err ** (-1.0 / (order_q + 1.0)),
                min_factor,
                max_factor,
            )
        h_new = jnp.minimum(h_f * factor, jnp.maximum(t_end - t_cur, h_min))
        h = jnp.where(done | nonfinite | underflow, h, h_new).astype(ctrl_dtype)

        return (
            n_acc,
            t_cur,
            h,
            node_times,
            y_hist,
            f_hist,
            n_rej,
            done,
            nonfinite,
            underflow,
        )

    def iteration(carry: Any, _: Any) -> tuple[Any, Any]:
        done, nonfinite, underflow = carry[-3:]
        active = ~(done | nonfinite | underflow)
        return jax.lax.cond(active, attempt, lambda state: state, carry), None

    initial_finite = (
        jnp.all(jnp.isfinite(y_hist0[0]))
        & jnp.all(jnp.isfinite(f_hist0[0]))
        & jnp.isfinite(span)
    )
    zero_duration = times_in.shape[0] == 1
    initial_underflow = initial_finite & (
        ~bounds_exact | ((span <= 0) & ~jnp.asarray(zero_duration))
    )
    init = (
        jnp.asarray(0, dtype=jnp.int32),
        t0,
        h0,
        node_times0,
        y_hist0,
        f_hist0,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(zero_duration) & initial_finite & bounds_exact,
        ~initial_finite,
        initial_underflow,
    )
    final, _ = jax.lax.scan(iteration, init, None, length=max_steps)
    (
        n_acc,
        t_cur,
        _h,
        node_times,
        y_hist,
        f_hist,
        n_rej,
        done,
        nonfinite,
        underflow,
    ) = final

    valid = indices <= n_acc
    final_t = node_times[n_acc]
    final_y = y_hist[n_acc]
    node_times = jnp.where(valid, node_times, final_t)
    y_hist = jnp.where(valid.reshape((-1,) + (1,) * y0.ndim), y_hist, final_y)
    if subdivision:
        node_times = node_times[: max_steps + 2]
        y_hist = y_hist[: max_steps + 2]
        valid = valid[: max_steps + 2]

    exhausted = ~(done | nonfinite | underflow)
    warnings = ()
    if _maybe_concrete_bool(nonfinite) is True:
        warnings = (
            "Adaptive integration stopped on non-finite state, dynamics, "
            "or error normalization; inspect the retained trajectory.",
        )
    elif _maybe_concrete_bool(underflow) is True:
        warnings = (
            "Adaptive integration cannot resolve a tolerable step at the "
            "minimum step size or time precision; integration is incomplete.",
        )
    elif _maybe_concrete_bool(exhausted) is True:
        warnings = (
            "Adaptive integration exhausted max_steps before reaching "
            "the requested endpoint; integration is incomplete.",
        )

    info = SolverInfo(
        name="adaptive_predictor_corrector",
        method="caputo_adaptive_pece",
        fractional_order=alpha,
        step_size=None,
        n_steps=_diagnostic_value(n_acc),
        diagnostics={
            "history": "full",
            "grid": "adaptive",
            "estimator": solver.error_estimator,
            "estimator_stability": "experimental" if subdivision else "provisional",
            "error_norm": "max" if subdivision else "rms",
            "trial_substeps": 4 if subdivision else 2,
            "rtol": float(solver.rtol),
            "atol": float(solver.atol),
            "max_steps": max_steps,
            "n_nodes": _diagnostic_value(n_acc + 1),
            "n_accepted": _diagnostic_value(n_acc),
            "n_rejected": _diagnostic_value(n_rej),
            "n_attempted": _diagnostic_value(n_acc + n_rej),
            "reached_t_end": _diagnostic_value(done),
            "success": _diagnostic_value(done),
            "max_steps_reached": _diagnostic_value(exhausted),
            "nonfinite_detected": _diagnostic_value(nonfinite),
            "step_size_underflow": _diagnostic_value(underflow),
            "valid_mask": _diagnostic_value(valid),
            "last_time": _diagnostic_value(final_t),
            "requested_t_end": _diagnostic_value(requested_t_end),
            "time_bounds_representable": _diagnostic_value(bounds_exact),
            "minimum_step": _diagnostic_value(h_min),
        },
        warnings=warnings,
    )
    return SimulationResult(ts=node_times, latent_state=y_hist, solver_info=info)
