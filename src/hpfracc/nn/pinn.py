"""Experimental physics-informed fractional residual losses."""

from __future__ import annotations

from collections.abc import Callable
from math import isfinite
from typing import Any

from hpfracc._backend import get_jax, get_jnp, is_tracer_conversion_error
from hpfracc.nn.fode import mse_loss
from hpfracc.ops.base import HistoryMethod
from hpfracc.ops.fractional import caputo
from hpfracc.typing import DynamicsFn, PyTree

_PINN_CTX = "hpfracc.nn physics-informed losses"


def _validate_nonnegative_weight(weight: float, *, name: str) -> float:
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        msg = f"Expected non-negative finite {name}, got {weight!r}."
        raise ValueError(msg)
    val = float(weight)
    if not isfinite(val) or val < 0.0:
        msg = f"Expected non-negative finite {name}, got {weight!r}."
        raise ValueError(msg)
    return val


def _infer_uniform_dt(times: Any) -> float:
    import numpy as np

    try:
        concrete = np.asarray(times, dtype=float)
    except (TypeError, ValueError) as exc:
        if is_tracer_conversion_error(exc):
            msg = (
                "Cannot infer uniform dt from traced ts inside JIT for non-'full' "
                "history or vector order; pass dt= explicitly."
            )
            raise ValueError(msg) from exc
        raise ValueError("Expected real finite time nodes ts.") from exc

    if concrete.ndim != 1 or concrete.shape[0] < 2:
        raise ValueError("Expected 1-D time grid ts with at least 2 points.")
    if not np.all(np.isfinite(concrete)):
        raise ValueError("Expected finite time nodes ts.")
    diffs = np.diff(concrete)
    if not np.all(diffs > 0.0):
        raise ValueError("Expected strictly increasing time nodes ts.")
    if not np.allclose(diffs, diffs[0], rtol=1e-5, atol=1e-12):
        msg = (
            "Non-uniform ts requires history='full' and scalar order when dt is not "
            "supplied; pass a uniform grid or omit non-'full' history options."
        )
        raise ValueError(msg)
    return float(diffs[0])


def _evaluate_dynamics(
    times: Any,
    trajectory: Any,
    dynamics: DynamicsFn,
    params: PyTree,
    *,
    inputs: PyTree | None = None,
) -> Any:
    jax, jnp = get_jax(_PINN_CTX), get_jnp(_PINN_CTX)
    n_time = int(times.shape[0])
    out_dtype = jnp.result_type(trajectory, float)
    has_time_inputs = (
        inputs is not None
        and getattr(inputs, "ndim", 0) >= 1
        and inputs.shape[0] == n_time
    )

    if has_time_inputs:
        rhs = jax.vmap(
            lambda ti, yi, ii: dynamics(ti, yi, params, rng_key=None, inputs=ii)
        )(times, trajectory, inputs)
    else:
        rhs = jax.vmap(
            lambda ti, yi: dynamics(ti, yi, params, rng_key=None, inputs=inputs)
        )(times, trajectory)

    rhs_arr = jnp.asarray(rhs, dtype=out_dtype)
    if rhs_arr.shape != trajectory.shape:
        msg = (
            "Expected vectorized dynamics output to match trajectory shape "
            f"{trajectory.shape}; got {rhs_arr.shape}."
        )
        raise ValueError(msg)
    return rhs_arr


def caputo_residual(
    ts: Any,
    trajectory: Any,
    dynamics: DynamicsFn,
    params: PyTree,
    *,
    order: Any,
    dt: float | None = None,
    inputs: PyTree | None = None,
    history: HistoryMethod | str = HistoryMethod.FULL,
    window_steps: int = 64,
    soe_poles: int = 8,
    soe_t_max: float | None = None,
    soe_fit: str = "legacy",
    soe_scan: str = "auto",
    exclude_initial: bool = True,
) -> Any:
    """Evaluate the Caputo FDE residual ``D_C^order y(t) - f(t, y(t), params)``.

    When ``dt`` is ``None`` and ``history="full"`` with scalar ``order``,
    ``caputo`` is called with ``t=ts`` so both uniform and non-uniform grids are
    differentiable without tracing Python grid checks. Because the Caputo L1
    approximation evaluates to zero at ``t = ts[0]`` while ``f(ts[0], y[0])``
    need not vanish, ``exclude_initial=True`` (default) drops index ``0``.
    """

    jnp = get_jnp(_PINN_CTX)
    times = jnp.asarray(ts)
    traj = jnp.asarray(trajectory)
    if times.ndim != 1 or times.shape[0] < 2:
        raise ValueError("Expected 1-D time grid ts with at least 2 points.")
    if traj.ndim < 1 or traj.shape[0] != times.shape[0]:
        msg = (
            f"Expected trajectory leading axis to match ts length ({times.shape[0]}); "
            f"got shape {traj.shape}."
        )
        raise ValueError(msg)

    history_method = HistoryMethod(history)
    order_ndim = getattr(jnp.asarray(order), "ndim", 0)
    if dt is not None:
        deriv = caputo(
            traj,
            dt=dt,
            order=order,
            history=history_method,
            window_steps=window_steps,
            soe_poles=soe_poles,
            soe_t_max=soe_t_max,
            soe_fit=soe_fit,
            soe_scan=soe_scan,
        )
    elif history_method is HistoryMethod.FULL and order_ndim == 0:
        deriv = caputo(traj, t=times, order=order)
    else:
        dt_inferred = _infer_uniform_dt(times)
        deriv = caputo(
            traj,
            dt=dt_inferred,
            order=order,
            history=history_method,
            window_steps=window_steps,
            soe_poles=soe_poles,
            soe_t_max=soe_t_max,
            soe_fit=soe_fit,
            soe_scan=soe_scan,
        )

    rhs = _evaluate_dynamics(times, traj, dynamics, params, inputs=inputs)
    residual = jnp.asarray(deriv, dtype=rhs.dtype) - rhs
    return residual[1:] if exclude_initial else residual


def caputo_pinn_loss(
    ts: Any,
    trajectory: Any,
    dynamics: DynamicsFn,
    params: PyTree,
    *,
    order: Any,
    dt: float | None = None,
    initial_condition: Any | None = None,
    ic_weight: float = 1.0,
    observations: Any | None = None,
    obs_indices: Any | None = None,
    obs_weight: float = 1.0,
    residual_weight: float = 1.0,
    inputs: PyTree | None = None,
    history: HistoryMethod | str = HistoryMethod.FULL,
    window_steps: int = 64,
    soe_poles: int = 8,
    soe_t_max: float | None = None,
    soe_fit: str = "legacy",
    soe_scan: str = "auto",
    exclude_initial: bool = True,
) -> Any:
    """Compute a composite Caputo PINN residual, IC, and observation loss."""

    jnp = get_jnp(_PINN_CTX)
    res_w = _validate_nonnegative_weight(residual_weight, name="residual_weight")
    ic_w = _validate_nonnegative_weight(ic_weight, name="ic_weight")
    obs_w = _validate_nonnegative_weight(obs_weight, name="obs_weight")

    traj = jnp.asarray(trajectory)
    residual = caputo_residual(
        ts,
        traj,
        dynamics,
        params,
        order=order,
        dt=dt,
        inputs=inputs,
        history=history,
        window_steps=window_steps,
        soe_poles=soe_poles,
        soe_t_max=soe_t_max,
        soe_fit=soe_fit,
        soe_scan=soe_scan,
        exclude_initial=exclude_initial,
    )
    loss = jnp.asarray(res_w, dtype=residual.dtype) * jnp.mean(residual**2)
    if initial_condition is not None:
        loss = loss + jnp.asarray(ic_w, dtype=loss.dtype) * mse_loss(
            traj[0], initial_condition
        )
    if observations is not None:
        pred_obs = traj[obs_indices] if obs_indices is not None else traj
        loss = loss + jnp.asarray(obs_w, dtype=loss.dtype) * mse_loss(
            pred_obs, observations
        )
    return loss


def ansatz_pinn_loss(
    ansatz: Callable[[Any, PyTree], Any],
    ts: Any,
    dynamics: DynamicsFn,
    params: PyTree,
    *,
    order: Any,
    dt: float | None = None,
    initial_condition: Any | None = None,
    ic_weight: float = 1.0,
    observations: Any | None = None,
    obs_indices: Any | None = None,
    obs_weight: float = 1.0,
    residual_weight: float = 1.0,
    inputs: PyTree | None = None,
    history: HistoryMethod | str = HistoryMethod.FULL,
    window_steps: int = 64,
    soe_poles: int = 8,
    soe_t_max: float | None = None,
    soe_fit: str = "legacy",
    soe_scan: str = "auto",
    exclude_initial: bool = True,
) -> Any:
    """Evaluate a parametric trajectory ansatz ``ansatz(ts, params)`` in a PINN loss."""

    trajectory = ansatz(ts, params)
    return caputo_pinn_loss(
        ts,
        trajectory,
        dynamics,
        params,
        order=order,
        dt=dt,
        initial_condition=initial_condition,
        ic_weight=ic_weight,
        observations=observations,
        obs_indices=obs_indices,
        obs_weight=obs_weight,
        residual_weight=residual_weight,
        inputs=inputs,
        history=history,
        window_steps=window_steps,
        soe_poles=soe_poles,
        soe_t_max=soe_t_max,
        soe_fit=soe_fit,
        soe_scan=soe_scan,
        exclude_initial=exclude_initial,
    )
