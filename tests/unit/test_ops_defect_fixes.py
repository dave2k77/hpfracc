"""Regression tests for hp.ops numerical-core defect fixes (OP-F01..OP-F04)."""

from __future__ import annotations

import subprocess
import sys
import warnings

import jax
import jax.numpy as jnp
import mpmath as mp
import numpy as np
import pytest

from hpfracc.ops import (
    FractionalOrder,
    caputo,
    grunwald_letnikov,
    kernels,
    riemann_liouville,
    validate_order,
)
from hpfracc.ops import fractional as ops_fractional
from hpfracc.ops.orders import as_order

mp.mp.dps = 60


@pytest.mark.parametrize("alpha_val", [0.05, 0.5, 0.95, 1.0 - 1e-5])
@pytest.mark.parametrize("dtype,wide,tol", [
    (jnp.float32, False, 5e-6),
    (jnp.float32, True, 5e-6),
    (jnp.float64, True, 1e-12),
])
def test_op_f01_l1_weights_avoid_cancellation(alpha_val, dtype, wide, tol):
    n = 4096
    with jax.enable_x64(wide):
        a_jnp = jnp.asarray(alpha_val, dtype=dtype)
        for fn in (ops_fractional._l1_weights, kernels._l1_weights):
            weights = fn(a_jnp, n)
            assert weights.dtype == dtype
            a_mp = mp.mpf(repr(float(a_jnp)))
            b_exact = 1 - a_mp
            b_typed = mp.mpf(repr(float(jnp.asarray(1.0, dtype=dtype) - a_jnp)))
            input_tol = 1e-11 if (dtype == jnp.float64 and alpha_val > 0.99) else tol
            for k in (0, 1, 10, 100, 1000, 4095):
                ref_typed = mp.mpf(k + 1) ** b_typed - mp.mpf(k) ** b_typed
                ref_exact = mp.mpf(k + 1) ** b_exact - mp.mpf(k) ** b_exact
                got = mp.mpf(repr(float(weights[k])))
                rel_typed = float(abs(got - ref_typed) / abs(ref_typed))
                rel_exact = float(abs(got - ref_exact) / abs(ref_exact))
                assert rel_typed <= tol, (
                    f"k={k}, alpha={alpha_val}, rel_typed={rel_typed}"
                )
                assert rel_exact <= input_tol, (
                    f"k={k}, alpha={alpha_val}, rel_exact={rel_exact}"
                )


@pytest.mark.parametrize("dtype,wide,tol", [
    (jnp.float32, False, 2e-6),
    (jnp.float32, True, 2e-6),
    (jnp.float64, True, 1e-13),
])
def test_op_f01_caputo_uses_rgamma1p_accurately(dtype, wide, tol):
    with jax.enable_x64(wide):
        dt = 0.05
        n = 32
        t = jnp.arange(n, dtype=dtype) * dt
        alpha_scalar = jnp.asarray(0.05, dtype=dtype)
        out_scalar = caputo(t, dt=dt, order=alpha_scalar)
        a_mp = mp.mpf(repr(float(alpha_scalar)))
        ref_end = float((mp.mpf(repr(float(t[-1]))) ** (1 - a_mp)) / mp.gamma(2 - a_mp))
        assert abs(float(out_scalar[-1]) - ref_end) / ref_end <= tol

        # Vector per-state order
        t_2d = jnp.stack([t, 2.0 * t], axis=-1)
        alpha_vec = jnp.asarray([0.05, 0.95], dtype=dtype)
        out_vec = caputo(t_2d, dt=dt, order=alpha_vec)
        assert out_vec.dtype == dtype
        for idx, scale in enumerate((1.0, 2.0)):
            am = mp.mpf(repr(float(alpha_vec[idx])))
            t_end = mp.mpf(repr(float(t[-1])))
            ref = float(scale * (t_end ** (1 - am)) / mp.gamma(2 - am))
            assert abs(float(out_vec[-1, idx]) - ref) / ref <= tol

        # Nonuniform grid
        t_nu = (jnp.arange(n, dtype=dtype) / (n - 1)) ** 2
        out_nu = caputo(t_nu, t=t_nu, order=alpha_scalar)
        assert out_nu.dtype == dtype
        t_nu_end = mp.mpf(repr(float(t_nu[-1])))
        ref_nu = float((t_nu_end ** (1 - a_mp)) / mp.gamma(2 - a_mp))
        assert abs(float(out_nu[-1]) - ref_nu) / ref_nu <= tol


@pytest.mark.parametrize("n", [1, 8])
@pytest.mark.parametrize("wide", [False, True])
def test_op_f01_l1_weights_and_caputo_autodiff(n, wide):
    with jax.enable_x64(wide):
        dtype = jnp.float64 if wide else jnp.float32
        a0 = jnp.asarray(0.55, dtype=dtype)
        h = 1e-5 if wide else 5e-4

        def w_sum(a):
            return jnp.sum(ops_fractional._l1_weights(a, n))

        g_ad = jax.grad(w_sum)(a0)
        g_jit = jax.jit(jax.grad(w_sum))(a0)
        val_jvp, tan_jvp = jax.jvp(w_sum, (a0,), (jnp.ones_like(a0),))
        val_vjp, vjp_fn = jax.vjp(w_sum, a0)
        (g_vjp,) = vjp_fn(jnp.ones_like(val_vjp))
        assert jnp.isfinite(g_ad) and jnp.isfinite(g_jit)
        assert jnp.isfinite(tan_jvp) and jnp.isfinite(g_vjp)
        np.testing.assert_allclose(g_ad, g_jit, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(tan_jvp, g_ad, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(g_vjp, g_ad, rtol=1e-6, atol=1e-6)

        if n == 1:
            assert float(g_ad) == 0.0
        else:
            g_fd = (w_sum(a0 + h) - w_sum(a0 - h)) / (2 * h)
            np.testing.assert_allclose(g_ad, g_fd, rtol=5e-3 if not wide else 1e-6)

        t = jnp.arange(n, dtype=dtype) * 0.1
        x = t**2 + 1.0

        def cap_loss(a):
            return jnp.sum(caputo(x, dt=0.1, order=a) ** 2)

        cg_ad = jax.grad(cap_loss)(a0)
        cg_jit = jax.jit(jax.grad(cap_loss))(a0)
        assert jnp.isfinite(cg_ad) and jnp.isfinite(cg_jit)
        if n == 1:
            assert float(cg_ad) == 0.0
        else:
            cg_fd = (cap_loss(a0 + h) - cap_loss(a0 - h)) / (2 * h)
            np.testing.assert_allclose(cg_jit, cg_fd, rtol=5e-3 if not wide else 1e-6)


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("n", [1, 8])
@pytest.mark.parametrize("order_kind", ["f32", "py_float"])
def test_op_f02_float32_and_complex64_dtype_preservation(wide, n, order_kind):
    with jax.enable_x64(wide):
        order = jnp.asarray(0.5, dtype=jnp.float32) if order_kind == "f32" else 0.5
        x_f32 = jnp.linspace(1.0, 2.0, n, dtype=jnp.float32)
        x_c64 = x_f32.astype(jnp.complex64) * (1.0 + 0.25j)

        configs = [
            {"history": "full"},
            {"history": "fft"},
            {"history": "short_memory", "window_steps": 4},
            {"history": "soe", "soe_fit": "legacy", "soe_poles": 6},
            {"history": "soe", "soe_fit": "scaled_tail", "soe_poles": 6},
        ]
        for fn in (caputo, grunwald_letnikov, riemann_liouville):
            for kw in configs:
                def run_op(sig, _kw=kw, _fn=fn):
                    return _fn(sig, dt=0.1, order=order, **_kw)

                eager_f32 = run_op(x_f32)
                assert eager_f32.dtype == jnp.float32
                jitted_f32 = jax.jit(run_op)(x_f32)
                assert jitted_f32.dtype == jnp.float32

                eager_c64 = run_op(x_c64)
                assert eager_c64.dtype == jnp.complex64
                jitted_c64 = jax.jit(run_op)(x_c64)
                assert jitted_c64.dtype == jnp.complex64

        t_f32 = jnp.linspace(0.0, 1.0, n, dtype=jnp.float32)
        nu_f32 = caputo(x_f32, t=t_f32, order=order)
        assert nu_f32.dtype == jnp.float32
        nu_jit = jax.jit(lambda x, t_: caputo(x, t=t_, order=order))(x_f32, t_f32)
        assert nu_jit.dtype == jnp.float32


def test_op_f02_float64_preserved_under_x64():
    with jax.enable_x64(True):
        order_f64 = jnp.asarray(0.5, dtype=jnp.float64)
        x_f64 = jnp.linspace(1.0, 2.0, 8, dtype=jnp.float64)
        for fn in (caputo, grunwald_letnikov, riemann_liouville):
            for hist in ("full", "fft", "short_memory", "soe"):
                res = fn(x_f64, dt=0.1, order=order_f64, history=hist)
                assert res.dtype == jnp.float64

        order_f32 = jnp.asarray(0.5, dtype=jnp.float32)
        for wfn in (
            ops_fractional._gl_weights,
            ops_fractional._l1_weights,
            kernels._gl_weights,
            kernels._l1_weights,
        ):
            assert wfn(order_f32, 1).dtype == jnp.float32
            assert wfn(order_f32, 8).dtype == jnp.float32
        soe_w = kernels._soe_weights(order_f32, 8, n_poles=4, t_max=1.0)
        assert soe_w.dtype == jnp.float32


@pytest.mark.parametrize("bad_order", [
    0.5 + 0.1j,
    0.5 + 0j,
    np.asarray(0.5 + 0.1j),
    np.asarray([0.3, 0.5 + 0j]),
    jnp.asarray(0.5 + 0.1j),
    jnp.asarray([0.3, 0.5 + 0j]),
    jnp.array([]),
    np.array([]),
    jnp.zeros((2, 0)),
    [],
    (),
    True,
    False,
    jnp.array([True]),
    np.array([False]),
    "0.5",
    None,
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    1.0,
    -0.1,
    1.1,
    [0.5, 1.0],
])
def test_op_f03_as_order_rejects_invalid_without_warnings(bad_order):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            as_order(bad_order)
    assert caught == []


def test_op_f03_as_order_rejects_traced_complex_bool_and_empty_in_jit():
    with pytest.raises(ValueError):
        jax.jit(lambda a: as_order(a))(jnp.asarray(0.5 + 0.1j))
    with pytest.raises(ValueError):
        jax.jit(lambda a: as_order(a))(jnp.asarray(True))
    with pytest.raises(ValueError):
        jax.jit(lambda a: as_order(a))(jnp.array([]))


@pytest.mark.parametrize("bad_scalar", [
    0.5 + 0.1j,
    0.5 + 0j,
    np.asarray(0.5 + 0j),
    jnp.asarray(0.5 + 0j),
    True,
    False,
    "0.5",
    None,
    float("nan"),
    float("inf"),
    float("-inf"),
    0.0,
    1.0,
])
def test_op_f03_validate_order_and_fractional_order_reject_invalid(bad_scalar):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        with pytest.raises(ValueError):
            validate_order(bad_scalar)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            FractionalOrder(bad_scalar)  # type: ignore[arg-type]
    assert caught == []


def test_op_f03_orders_module_preserves_lazy_jax_import():
    script = """
import importlib.abc
import sys

class NoJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'jax' or fullname.startswith('jax.'):
            raise ModuleNotFoundError('JAX deliberately unavailable', name=fullname)

sys.meta_path.insert(0, NoJax())
from hpfracc.ops.orders import FractionalOrder, as_order, validate_order
assert FractionalOrder(0.5).alpha == 0.5
assert validate_order(0.5) == 0.5
assert as_order(0.5) == 0.5
for bad in (0.5 + 0.1j, [], True, '0.5', None, float('inf')):
    try:
        as_order(bad)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Expected ValueError for {bad!r}')
assert 'jax' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )


@pytest.mark.parametrize("bad_dt", [
    float("inf"),
    float("-inf"),
    float("nan"),
    0.0,
    -0.1,
    True,
    False,
    0.1 + 0j,
    jnp.asarray(True),
    jnp.asarray(0.1 + 0j),
    "0.1",
])
def test_op_f03_validate_dt_rejects_invalid(bad_dt):
    x = jnp.array([1.0, 2.0])
    with pytest.raises(ValueError):
        ops_fractional._validate_dt(bad_dt)
    with pytest.raises(ValueError):
        caputo(x, dt=bad_dt, order=0.5)  # type: ignore[arg-type]


def test_op_f03_validate_time_nodes_rejects_complex_and_bool():
    x = jnp.array([1.0, 2.0])
    with pytest.raises(ValueError, match="real numeric"):
        caputo(x, t=jnp.array([0.0, 1.0]) + 0.1j, order=0.5)
    with pytest.raises(ValueError, match="real numeric"):
        caputo(x, t=jnp.array([False, True]), order=0.5)
    with pytest.raises(ValueError, match="real numeric"):
        jax.jit(lambda t_: caputo(x, t=t_, order=0.5))(jnp.array([0.0, 1.0]) + 0.1j)


def test_op_f03_valid_orders_remain_differentiable():
    x = jnp.stack([jnp.linspace(0.0, 1.0, 8), jnp.linspace(1.0, 2.0, 8)], axis=-1)
    g_s = jax.jit(jax.grad(lambda a: jnp.sum(caputo(x, dt=0.1, order=a) ** 2)))(0.5)
    g_v = jax.jit(jax.grad(lambda a: jnp.sum(caputo(x, dt=0.1, order=a) ** 2)))(
        jnp.array([0.3, 0.7])
    )
    assert jnp.isfinite(g_s) and jnp.all(jnp.isfinite(g_v))


@pytest.mark.parametrize("wide,cdtype,tol", [
    (False, jnp.complex64, 2e-5),
    (True, jnp.complex64, 2e-5),
    (True, jnp.complex128, 1e-11),
])
@pytest.mark.parametrize("n", [1, 16, 17])
@pytest.mark.parametrize("vector", [False, True])
def test_op_f04_fft_complex_signals_and_gradients(wide, cdtype, tol, n, vector):
    with jax.enable_x64(wide):
        rdtype = jnp.float32 if cdtype == jnp.complex64 else jnp.float64
        t = jnp.arange(n, dtype=rdtype) * 0.05
        if vector:
            x = jnp.stack([
                (jnp.sin(2.0 * t) + 1j * jnp.cos(2.0 * t)).astype(cdtype),
                ((t + 0.5) ** 2 + 1j * (0.3 - t)).astype(cdtype),
            ], axis=-1)
            order = jnp.asarray([0.35, 0.75], dtype=rdtype)
        else:
            x = (jnp.exp(1j * 2.0 * t) + 0.2 * t**2).astype(cdtype)
            order = jnp.asarray(0.6, dtype=rdtype)

        for fn in (caputo, grunwald_letnikov, riemann_liouville):
            out_fft = fn(x, dt=0.05, order=order, history="fft")
            out_full = fn(x, dt=0.05, order=order, history="full")
            out_re = fn(jnp.real(x), dt=0.05, order=order, history="fft")
            out_im = fn(jnp.imag(x), dt=0.05, order=order, history="fft")
            out_split = out_re + 1j * out_im

            assert out_fft.dtype == cdtype
            assert out_fft.shape == x.shape
            np.testing.assert_allclose(out_fft, out_full, rtol=tol, atol=tol)
            np.testing.assert_allclose(out_fft, out_split, rtol=tol, atol=tol)

            def loss(a, sig, _fn=fn):
                val = _fn(sig, dt=0.05, order=a, history="fft")
                return jnp.sum(val.real**2 + val.imag**2)

            def loss_full(a, sig, _fn=fn):
                val = _fn(sig, dt=0.05, order=a, history="full")
                return jnp.sum(val.real**2 + val.imag**2)

            g_a_fft = jax.jit(jax.grad(loss, argnums=0))(order, x)
            g_a_full = jax.grad(loss_full, argnums=0)(order, x)
            assert jnp.all(jnp.isfinite(g_a_fft))
            np.testing.assert_allclose(g_a_fft, g_a_full, rtol=tol, atol=tol)

            g_x_fft = jax.jit(jax.grad(loss, argnums=1))(order, x)
            g_x_full = jax.grad(loss_full, argnums=1)(order, x)
            assert jnp.all(jnp.isfinite(g_x_fft))
            grad_x_tol = 1e-4 if cdtype == jnp.complex64 else tol
            np.testing.assert_allclose(
                g_x_fft, g_x_full, rtol=grad_x_tol, atol=grad_x_tol
            )
