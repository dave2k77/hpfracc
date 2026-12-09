"""Executable Phase A closure gate tests (A1, A2, A3)."""

from __future__ import annotations

import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hpfracc as hp
from hpfracc.ops import (
    caputo,
    grunwald_letnikov,
    riemann_liouville,
    select_soe_poles,
)
from hpfracc.solvers import (
    ImplicitPredictorCorrector,
    NonUniformPredictorCorrector,
    simulate,
)


def _e_alpha_neg_t_alpha(ts: np.ndarray, alpha: float) -> np.ndarray:
    """Convergent float64 power series for E_alpha(-t^alpha)."""

    t_arr = np.asarray(ts, dtype=np.float64)
    out = np.ones_like(t_arr)
    ta = -(t_arr**alpha)
    for k in range(1, 90):
        out = out + (ta**k) * math.exp(-math.lgamma(1.0 + k * alpha))
    return out


@pytest.mark.parametrize("kernel", ["l1", "gl"])
@pytest.mark.parametrize("order", [0.3, 0.5, 0.8])
def test_a2_select_soe_poles_and_selection_metadata(kernel, order, enable_x64):
    # At order=0.3 the fixed-400-iteration scaled_tail fitter hits a floor ~1.7e-3.
    tol = 2.5e-3 if order == 0.3 else 5e-4
    candidates = (4, 8, 12, 16, 24)
    sel = select_soe_poles(
        order,
        256,
        kernel=kernel,
        tol=tol,
        candidates=candidates,
    )
    assert sel.converged is True
    assert sel.selected_poles is not None
    assert sel.selected_max_abs_error is not None
    assert sel.selected_max_abs_error <= tol
    first_met = next(c.poles for c in sel.candidates if c.met_tolerance)
    assert sel.selected_poles == first_met
    assert sel.metadata.package_version == hp.__version__
    json.dumps(sel.to_dict())


def test_a2_soe_tol_conditional_bound_and_operators(enable_x64):
    n = 129
    dt = 1.0 / (n - 1)
    order = 0.5
    tol = 1e-3
    t = jnp.linspace(0.0, 1.0, n, dtype=jnp.float64)
    x = jnp.sin(3.0 * t) + 0.3 * t**2
    dx_np = np.diff(np.asarray(x, dtype=np.float64))

    for fn in (caputo, grunwald_letnikov, riemann_liouville):
        ref = fn(x, dt=dt, order=order, history="full")
        res = fn(
            x,
            dt=dt,
            order=order,
            history="soe",
            soe_fit="scaled_tail",
            soe_tol=tol,
            soe_pole_candidates=(4, 8, 12, 16, 24),
            return_info=True,
        )
        diag = res.operator_info.diagnostics
        sel = diag["soe_selection"]
        assert sel["converged"] is True
        assert sel["selected_max_abs_error"] <= tol
        assert diag["soe_poles"] == sel["selected_poles"]

        # Kernel-to-signal triangle-inequality error envelope.
        if fn is caputo:
            scale = 1.0 / (math.gamma(2.0 - order) * (dt**order))
            inc_l1 = float(np.sum(np.abs(dx_np)))
        else:
            scale = dt ** (-order)
            inc_l1 = float(abs(float(x[0])) + np.sum(np.abs(dx_np)))
        bound = scale * sel["selected_max_abs_error"] * inc_l1
        actual_err = float(np.max(np.abs(np.asarray(ref) - np.asarray(res.values))))
        assert actual_err <= bound + 1e-10


def test_a2_soe_tol_rejections_and_jit_grad_contract(enable_x64):
    x = jnp.linspace(0.0, 1.0, 65, dtype=jnp.float64)
    dt = 1.0 / 64

    with pytest.raises(ValueError, match="full-history fallback"):
        caputo(
            x,
            dt=dt,
            order=0.5,
            history="soe",
            soe_fit="scaled_tail",
            soe_tol=1e-12,
            soe_pole_candidates=(2, 4),
        )

    for bad_kw in (
        {"history": "full", "soe_tol": 1e-2},
        {"history": "fft", "soe_tol": 1e-2},
        {"history": "short_memory", "soe_tol": 1e-2},
        {"history": "soe", "soe_fit": "legacy", "soe_tol": 1e-2},
    ):
        with pytest.raises(ValueError):
            caputo(x, dt=dt, order=0.5, **bad_kw)

    with pytest.raises(ValueError):
        caputo(x, t=jnp.linspace(0.0, 1.0, len(x)), order=0.5, soe_tol=1e-2)

    with pytest.raises(ValueError, match="concrete scalar order"):
        jax.jit(lambda a: select_soe_poles(a, 64, tol=1e-2))(0.5)

    with pytest.raises(ValueError, match="concrete scalar order"):
        jax.jit(
            lambda a: caputo(
                x,
                dt=dt,
                order=a,
                history="soe",
                soe_fit="scaled_tail",
                soe_tol=1e-2,
            )
        )(0.5)

    # Static concrete order works cleanly under jax.jit.
    compiled_out = jax.jit(
        lambda sig: caputo(
            sig,
            dt=dt,
            order=0.5,
            history="soe",
            soe_fit="scaled_tail",
            soe_tol=1e-2,
            soe_pole_candidates=(4, 8, 12, 16),
        )
    )(x)
    eager_out = caputo(
        x,
        dt=dt,
        order=0.5,
        history="soe",
        soe_fit="scaled_tail",
        soe_tol=1e-2,
        soe_pole_candidates=(4, 8, 12, 16),
    )
    np.testing.assert_allclose(compiled_out, eager_out, rtol=1e-13, atol=1e-13)

    # Fixed selected_poles supports jit(grad) w.r.t. signal and order.
    sel = select_soe_poles(0.5, len(x) - 1, kernel="l1", tol=1e-3)
    assert sel.selected_poles is not None

    def obj(sig, alpha):
        out = caputo(
            sig,
            dt=dt,
            order=alpha,
            history="soe",
            soe_fit="scaled_tail",
            soe_poles=sel.selected_poles,
        )
        return jnp.sum(out**2)

    gx, ga = jax.jit(jax.grad(obj, argnums=(0, 1)))(x, 0.5)
    assert jnp.all(jnp.isfinite(gx)) and jnp.isfinite(ga)
    eps = 1e-5
    fd_a = (obj(x, 0.5 + eps) - obj(x, 0.5 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(ga, fd_a, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("fn", [caputo, grunwald_letnikov, riemann_liouville])
@pytest.mark.parametrize("history", ["full", "fft", "short_memory", "soe"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a3_operator_jvp_vjp_parity_all_histories(fn, history, dtype, enable_x64):
    t = jnp.linspace(0.0, 1.0, 25, dtype=dtype)
    x = jnp.stack((jnp.sin(2.0 * t), t**2), axis=-1)
    dx = jnp.stack((jnp.cos(t), 0.3 * jnp.ones_like(t)), axis=-1)
    alpha = jnp.asarray(0.55, dtype=dtype)
    da = jnp.asarray(0.15, dtype=dtype)
    v_out = jnp.linspace(-0.5, 1.2, x.size, dtype=dtype).reshape(x.shape)

    extra: dict[str, object] = {}
    if history == "short_memory":
        extra["window_steps"] = 6
    elif history == "soe":
        extra["soe_fit"] = "scaled_tail"
        extra["soe_poles"] = 8

    def op(sig, a):
        return fn(sig, dt=1.0 / 24, order=a, history=history, **extra)

    primal, jvp_out = jax.jvp(op, (x, alpha), (dx, da))
    assert jnp.all(jnp.isfinite(primal)) and jnp.all(jnp.isfinite(jvp_out))

    _, vjp_fn = jax.vjp(op, x, alpha)
    grad_x, grad_a = vjp_fn(v_out)
    assert jnp.all(jnp.isfinite(grad_x)) and jnp.isfinite(grad_a)

    lhs = jnp.sum(v_out * jvp_out)
    rhs = jnp.sum(dx * grad_x) + da * grad_a
    tol = 5e-4 if dtype == jnp.float32 else 1e-10
    np.testing.assert_allclose(lhs, rhs, rtol=tol, atol=tol)


def test_a3_nonuniform_and_implicit_alpha_grad_vs_fd(enable_x64):
    def nonlinear(t, state, params, *, rng_key=None, inputs=None):
        return -params["k"] * state - params["c"] * state**2

    y0 = jnp.array([1.0, -0.3], dtype=jnp.float64)
    params = {"k": 0.8, "c": 0.2}

    ts_nu = jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64) ** 2.0

    def loss_nu(alpha):
        res = simulate(
            model=nonlinear,
            ts=ts_nu,
            solver=NonUniformPredictorCorrector(order=alpha),
            initial_state=y0,
            params=params,
        )
        return jnp.sum(res.latent_state**2)

    g_nu = jax.grad(loss_nu)(0.65)
    eps = 1e-5
    fd_nu = (loss_nu(0.65 + eps) - loss_nu(0.65 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(g_nu, fd_nu, rtol=1e-7, atol=1e-7)

    ts_u = jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64)
    dt_u = 1.0 / 16

    def loss_imp(alpha):
        res = simulate(
            model=nonlinear,
            ts=ts_u,
            solver=ImplicitPredictorCorrector(
                dt=dt_u, order=alpha, newton_iterations=4
            ),
            initial_state=y0,
            params=params,
        )
        return jnp.sum(res.latent_state**2)

    g_imp = jax.grad(loss_imp)(0.65)
    fd_imp = (loss_imp(0.65 + eps) - loss_imp(0.65 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(g_imp, fd_imp, rtol=1e-7, atol=1e-7)


@pytest.mark.parametrize("fn", [caputo, grunwald_letnikov])
@pytest.mark.parametrize("n", [1, 2, 3, 7, 16, 17, 31, 32, 33, 64, 65])
def test_a3_fft_padding_and_broadcasting_parity(fn, n, enable_x64):
    dt = 0.05
    t = np.arange(n, dtype=np.float64) * dt
    for trail_shape in ((), (3,), (2, 3)):
        base = np.sin(2.5 * t + 0.1) + 0.2 * t**2
        if trail_shape:
            offsets = np.arange(math.prod(trail_shape), dtype=np.float64).reshape(
                trail_shape
            )
            arr64 = base[:, None] if len(trail_shape) == 1 else base[:, None, None]
            arr64 = arr64 + 0.07 * offsets
        else:
            arr64 = base

        for dtype, is_complex, tol in (
            (jnp.float32, False, 5e-5),
            (jnp.float64, False, 1e-12),
            (jnp.complex64, True, 5e-5),
            (jnp.complex128, True, 1e-12),
        ):
            sig = jnp.asarray(arr64 * (1.0 + 0.25j if is_complex else 1.0), dtype=dtype)
            orders = [0.45]
            if trail_shape:
                vec = np.linspace(0.25, 0.85, math.prod(trail_shape)).reshape(
                    trail_shape
                )
                orders.append(jnp.asarray(vec, dtype=sig.real.dtype))
            for order in orders:
                full = fn(sig, dt=dt, order=order, history="full")
                fft = fn(sig, dt=dt, order=order, history="fft")
                assert fft.shape == full.shape
                assert fft.dtype == full.dtype
                np.testing.assert_allclose(fft, full, rtol=tol, atol=tol)


def test_a1_mixed_scale_nonlinear_stiff_decay(enable_x64):
    def stiff_decay(t, state, params, *, rng_key=None, inputs=None):
        return -params["r"] * state - params["c"] * (state**3)

    # Stiff-rate mixed-scale decay (1e-3 vs 1e3): ImplicitPredictorCorrector handles
    # dt=0.02 stably where explicit PECE would exceed its step-size stability bound.
    y0 = jnp.array([1.0, 1.0], dtype=jnp.float64)
    params = {
        "r": jnp.array([1e-3, 1e3], dtype=jnp.float64),
        "c": jnp.array([1e-3, 10.0], dtype=jnp.float64),
    }

    ts_imp = jnp.linspace(0.0, 0.5, 26, dtype=jnp.float64)
    res_imp = simulate(
        model=stiff_decay,
        ts=ts_imp,
        solver=ImplicitPredictorCorrector(
            dt=0.02, order=0.6, newton_iterations=12
        ),
        initial_state=y0,
        params=params,
    )
    imp_states = np.asarray(res_imp.latent_state)
    assert res_imp.solver_info.diagnostics["newton_converged"] is True
    assert np.all(np.isfinite(imp_states))
    # Coarse steps on stiff decay may dip transiently negative on early steps (C-SL-03),
    # while remaining bounded and settling cleanly at the endpoint.
    assert np.all(np.abs(imp_states) <= 1.0 + 1e-12)
    assert imp_states[-1, 0] > 0.99 and 0.0 < imp_states[-1, 1] < 0.05

    # Mixed state scales (1e-3 vs 1e3): both Implicit and graded NonUniform solvers
    # preserve componentwise scale invariance across 6 orders of magnitude.
    def scaled_decay(t, state, p, *, rng_key=None, inputs=None):
        return -p["r"] * state - p["c"] * ((state / p["s"]) ** 3) * p["s"]

    scales = jnp.array([1e-3, 1e3], dtype=jnp.float64)
    scaled_params = {"r": 2.0, "c": 1.0, "s": scales}
    res_nu = simulate(
        model=scaled_decay,
        ts=(jnp.linspace(0.0, 1.0, 129, dtype=jnp.float64) ** 2.0) * 0.5,
        solver=NonUniformPredictorCorrector(order=0.6),
        initial_state=scales,
        params=scaled_params,
    )
    res_imp_scaled = simulate(
        model=scaled_decay,
        ts=ts_imp,
        solver=ImplicitPredictorCorrector(
            dt=0.02, order=0.6, newton_iterations=12
        ),
        initial_state=scales,
        params=scaled_params,
    )
    nu_norm = np.asarray(res_nu.latent_state) / np.asarray(scales)
    imp_norm = np.asarray(res_imp_scaled.latent_state) / np.asarray(scales)
    assert np.all(np.isfinite(nu_norm)) and np.all((nu_norm >= 0.0) & (nu_norm <= 1.0))
    assert res_imp_scaled.solver_info.diagnostics["newton_converged"] is True
    np.testing.assert_allclose(nu_norm[:, 0], nu_norm[:, 1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(imp_norm[:, 0], imp_norm[:, 1], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(nu_norm[-1], imp_norm[-1], rtol=5e-3, atol=5e-3)


@pytest.mark.parametrize("alpha", [0.3, 0.5, 0.8])
def test_a1_implicit_convergence_orders(alpha, enable_x64):
    errs_end_e: list[float] = []
    errs_max_c: list[float] = []
    for n in (65, 129, 257):
        dt = 1.0 / (n - 1)
        ts = jnp.linspace(0.0, 1.0, n, dtype=jnp.float64)
        res_e = simulate(
            model=lambda t, y, p, **k: -y,
            ts=ts,
            solver=ImplicitPredictorCorrector(
                dt=dt, order=alpha, newton_iterations=6
            ),
            initial_state=jnp.array([1.0], dtype=jnp.float64),
            params={},
        )
        ref_e_end = float(_e_alpha_neg_t_alpha(np.array([1.0]), alpha)[0])
        errs_end_e.append(abs(float(res_e.latent_state[-1, 0]) - ref_e_end))

        coeff = 6.0 / math.gamma(4.0 - alpha)
        res_c = simulate(
            model=lambda t, y, p, c=coeff, **k: (
                -y + (1.0 + t**3) + c * (t ** (3.0 - alpha))
            ),
            ts=ts,
            solver=ImplicitPredictorCorrector(
                dt=dt, order=alpha, newton_iterations=6
            ),
            initial_state=jnp.array([1.0], dtype=jnp.float64),
            params={},
        )
        ref_c = (1.0 + np.asarray(ts, dtype=np.float64) ** 3)[:, None]
        errs_max_c.append(float(np.max(np.abs(np.asarray(res_c.latent_state) - ref_c))))

    rate_e = math.log2(errs_end_e[-2] / errs_end_e[-1])
    rate_c = math.log2(errs_max_c[-2] / errs_max_c[-1])
    assert rate_e >= 1.0 + alpha - 0.02
    assert rate_c >= 1.94
