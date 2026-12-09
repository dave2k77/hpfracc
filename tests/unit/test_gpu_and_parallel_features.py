"""Unit tests for TF32 contraction precision, parallel SOE scans, and vmap prob."""

from __future__ import annotations

import ast
import pathlib
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from hpfracc.nn import NeuralFODE
from hpfracc.ops import (
    caputo,
    grunwald_letnikov,
    kernels,
    riemann_liouville,
)
from hpfracc.ops._soe import _apply_soe, _fit_soe, _kernel_errors
from hpfracc.prob import (
    gaussian_log_likelihood,
    grid_calibrate_scalar,
    normalize_log_weights,
    posterior_predictive,
    simulate_stochastic,
    simulate_stochastic_ensemble,
    weighted_quantile,
)
from hpfracc.solvers import (
    ImplicitPredictorCorrector,
    NonUniformPredictorCorrector,
    PredictorCorrector,
)


def _linear_decay(t, state, params, *, rng_key=None, inputs=None):
    return -params["rate"] * state


def _const_diffusion(t, state, params, *, rng_key=None, inputs=None):
    return params["sigma"] * jnp.ones_like(state)


def test_no_unguarded_ast_matmul_operator_in_src():
    src_root = pathlib.Path(__file__).resolve().parents[2] / "src" / "hpfracc"
    offenders: list[str] = []
    for path in sorted(src_root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.MatMult):
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], f"Found bare @ matrix multiplication AST nodes: {offenders}"


def test_tf32_safe_soe_contractions_float32_wide_features():
    n, n_poles, n_feat = 128, 16, 256
    alpha = jnp.float32(0.55)
    t = jnp.linspace(0.0, 1.0, n, dtype=jnp.float32)
    offsets = jnp.arange(1, n_feat + 1, dtype=jnp.float32) / float(n_feat)
    values = jnp.sin(3.0 * t[:, None]) * offsets[None, :] + 0.1 * t[:, None]

    # Legacy weights path (_soe_weights)
    w_legacy = kernels._soe_weights(0.55, n, n_poles=n_poles, t_max=1.0, kernel="l1")
    rhos_l, coeffs_l = kernels._soe_components(
        0.55, n, n_poles=n_poles, t_max=1.0, kernel="l1"
    )
    w_host = (
        np.asarray(rhos_l, dtype=np.float64)[None, :] ** np.arange(n)[:, None]
    ) @ np.asarray(coeffs_l, dtype=np.float64)
    np.testing.assert_allclose(np.asarray(w_legacy), w_host, rtol=5e-6, atol=5e-6)

    # Scaled-tail fit + _kernel_errors + sequential/parallel application on wide matrix
    fit = _fit_soe(
        alpha, n, n_poles=n_poles, t_max=1.0, kernel="l1", method="scaled_tail"
    )
    y_seq = _apply_soe(values, fit, scan="sequential")
    y_par = _apply_soe(values, fit, scan="parallel")

    rhos64 = np.asarray(fit.rhos, dtype=np.float64)
    coeffs64 = np.asarray(fit.coefficients, dtype=np.float64)
    k_weights = np.r_[
        1.0,
        (rhos64[None, :] ** np.arange(n - 1)[:, None]) @ coeffs64,
    ]
    v64 = np.asarray(values, dtype=np.float64)
    y_host = np.stack(
        [np.convolve(v64[:, j], k_weights)[:n] for j in range(n_feat)], axis=-1
    )
    np.testing.assert_allclose(np.asarray(y_seq), y_host, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(np.asarray(y_par), y_host, rtol=2e-5, atol=2e-5)

    max_err, rel_err, is_finite = _kernel_errors(fit, alpha)
    assert bool(is_finite)
    assert float(max_err) < 5e-3 and float(rel_err) < 5e-3


@pytest.mark.parametrize("kernel", ["l1", "gl"])
@pytest.mark.parametrize("method", ["scaled_tail", "legacy"])
@pytest.mark.parametrize("n", [1, 2, 17, 64, 65, 255, 256, 257, 600])
def test_parallel_soe_scan_matches_sequential_across_lengths_and_dtypes(
    kernel, method, n, enable_x64
):
    fit = _fit_soe(0.6, n, n_poles=8, t_max=1.5, kernel=kernel, method=method)
    t = np.linspace(0.0, 1.5, n, dtype=np.float64)
    base = np.stack((np.sin(4.0 * t) + 0.2 * t**2, np.cos(2.0 * t)), axis=-1)

    for dtype, is_complex, tol in (
        (jnp.float32, False, 5e-5),
        (jnp.float64, False, 1e-11),
        (jnp.complex64, True, 5e-5),
        (jnp.complex128, True, 1e-11),
    ):
        sig_np = base * (1.0 + 0.3j) if is_complex else base
        sig = jnp.asarray(sig_np, dtype=dtype)
        seq = jax.jit(lambda z: _apply_soe(z, fit, scan="sequential"))(sig)
        par = jax.jit(lambda z: _apply_soe(z, fit, scan="parallel"))(sig)
        assert par.shape == seq.shape
        assert par.dtype == seq.dtype
        np.testing.assert_allclose(np.asarray(par), np.asarray(seq), rtol=tol, atol=tol)


def test_parallel_soe_empty_features_vmap_and_grad(enable_x64):
    fit = _fit_soe(0.55, 300, n_poles=10, t_max=2.0, kernel="l1", method="scaled_tail")
    empty = jnp.zeros((16, 0), dtype=jnp.float64)
    out_empty = _apply_soe(empty, fit, scan="parallel")
    assert out_empty.shape == (16, 0) and out_empty.dtype == jnp.float64

    # Check gradients w.r.t. (x, alpha) match sequential scan and central FD,
    # including fast-decaying poles where rho^chunk_size -> 0 safely.
    n = 300
    t = jnp.linspace(0.0, 2.0, n, dtype=jnp.float64)
    x = jnp.stack((jnp.sin(3.0 * t), jnp.cos(t)), axis=-1)

    def make_obj(scan_mode):
        def obj(sig, a):
            out = caputo(
                sig,
                dt=2.0 / (n - 1),
                order=a,
                history="soe",
                soe_fit="scaled_tail",
                soe_poles=10,
                soe_scan=scan_mode,
            )
            return jnp.mean(out**2)

        return obj

    obj_seq = make_obj("sequential")
    obj_par = make_obj("parallel")
    gx_seq, ga_seq = jax.jit(jax.grad(obj_seq, argnums=(0, 1)))(x, 0.55)
    gx_par, ga_par = jax.jit(jax.grad(obj_par, argnums=(0, 1)))(x, 0.55)
    assert jnp.all(jnp.isfinite(gx_par)) and jnp.isfinite(ga_par)
    np.testing.assert_allclose(gx_par, gx_seq, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(ga_par, ga_seq, rtol=1e-10, atol=1e-10)

    eps = 1e-5
    fd_a = (obj_par(x, 0.55 + eps) - obj_par(x, 0.55 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(ga_par, fd_a, rtol=1e-7, atol=1e-7)

    # Outer vmap over batch axis compiles and matches sequential scan.
    batched = jnp.stack((x, 0.5 * x), axis=0)
    vmapped = jax.jit(
        jax.vmap(
            lambda sig: caputo(
                sig,
                dt=2.0 / (n - 1),
                order=0.55,
                history="soe",
                soe_fit="scaled_tail",
                soe_poles=8,
                soe_scan="parallel",
            )
        )
    )(batched)
    ref = jnp.stack(
        [
            caputo(
                b,
                dt=2.0 / (n - 1),
                order=0.55,
                history="soe",
                soe_fit="scaled_tail",
                soe_poles=8,
                soe_scan="sequential",
            )
            for b in batched
        ],
        axis=0,
    )
    np.testing.assert_allclose(vmapped, ref, rtol=1e-11, atol=1e-11)


def test_soe_compile_time_eval_folding_and_validation(enable_x64):
    # Traced alpha keeps an n-independent jaxpr without materializing length-n arrays.
    def trace_traced(n):
        return jax.make_jaxpr(
            lambda a: _fit_soe(
                a, n, n_poles=8, t_max=1.0, kernel="l1", method="scaled_tail"
            ).coefficients
        )(jnp.asarray(0.5, dtype=jnp.float64))

    assert len(trace_traced(32).jaxpr.eqns) == len(trace_traced(256).jaxpr.eqns)

    # Static concrete alpha folds the 400-iteration fit loop out of the jaxpr.
    static_jaxpr = jax.make_jaxpr(
        lambda x: x
        + _fit_soe(
            0.5, 128, n_poles=8, t_max=1.0, kernel="l1", method="scaled_tail"
        ).coefficients[0]
    )(jnp.asarray(1.0, dtype=jnp.float64))
    assert not any(
        eqn.primitive.name in ("while", "scan") for eqn in static_jaxpr.jaxpr.eqns
    )

    # Validation & diagnostics across operators.
    sig = jnp.linspace(0.0, 1.0, 129, dtype=jnp.float32)
    for fn in (caputo, grunwald_letnikov, riemann_liouville):
        with pytest.raises(ValueError, match="soe_scan"):
            fn(jnp.ones(1), dt=0.1, order=0.5, history="soe", soe_scan="bad")
        with pytest.raises(ValueError, match="soe_scan"):
            fn(sig, dt=0.01, order=0.5, history="full", soe_scan="bad")

    expected_auto = (
        "parallel"
        if jax.default_backend() in ("gpu", "cuda", "rocm", "tpu")
        else "sequential"
    )
    for fn in (caputo, grunwald_letnikov, riemann_liouville):
        res_auto = fn(
            sig,
            dt=1.0 / 128,
            order=0.5,
            history="soe",
            soe_fit="scaled_tail",
            soe_scan="auto",
            return_info=True,
        )
        assert res_auto.operator_info.diagnostics["soe_application"] == "recursive"
        assert res_auto.operator_info.diagnostics["soe_scan"] == expected_auto

        res_par = fn(
            sig,
            dt=1.0 / 128,
            order=0.5,
            history="soe",
            soe_fit="scaled_tail",
            soe_scan="parallel",
            return_info=True,
        )
        assert res_par.operator_info.diagnostics["soe_application"] == "recursive"
        assert res_par.operator_info.diagnostics["soe_scan"] == "parallel"
        assert res_par.operator_info.diagnostics["soe_chunk_size"] >= 2

    fit = _fit_soe(0.5, 32, n_poles=6, t_max=1.0, kernel="l1", method="scaled_tail")
    for bad_chunk in (0, -4, True, 2.5):
        with pytest.raises(ValueError, match="chunk_size"):
            _apply_soe(sig[:32], fit, scan="parallel", chunk_size=bad_chunk)


def test_vmap_calibration_and_posterior_predictive_parity(enable_x64):
    ts_u = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)
    dt_u = float(ts_u[1] - ts_u[0])
    ts_nu = jnp.linspace(0.0, 1.0, 9, dtype=jnp.float64) ** 1.5
    y0 = jnp.array([1.0, -0.4], dtype=jnp.float64)
    grid = jnp.array([0.2, 0.5, 0.8, 1.1], dtype=jnp.float64)

    for solver, ts, obs_fn in (
        (PredictorCorrector(dt=dt_u, order=0.7), ts_u, None),
        (
            ImplicitPredictorCorrector(dt=dt_u, order=0.7, newton_iterations=4),
            ts_u,
            None,
        ),
        (NonUniformPredictorCorrector(order=0.7), ts_nu, lambda x: 2.0 * x + 0.1),
    ):
        node = NeuralFODE(dynamics=_linear_decay, solver=solver, observe=obs_fn)
        true_res = node(ts=ts, initial_state=y0, params={"rate": 0.6})
        obs = true_res.observed if obs_fn is not None else true_res.latent_state

        cal = grid_calibrate_scalar(
            node,
            ts=ts,
            initial_state=y0,
            observations=obs,
            parameter_name="rate",
            parameter_grid=grid,
            noise_scale=0.1,
        )
        # Element-by-element scalar reference loop
        ref_ll = []
        ref_traj = []
        for val in grid:
            r = node(ts=ts, initial_state=y0, params={"rate": val})
            pred = r.observed if r.observed is not None else r.latent_state
            ref_traj.append(pred)
            ref_ll.append(
                gaussian_log_likelihood(pred, obs, noise_scale=0.1)
            )
        ref_ll_arr = jnp.asarray(ref_ll)
        ref_w = normalize_log_weights(ref_ll_arr)
        np.testing.assert_allclose(
            cal.log_likelihoods, ref_ll_arr, rtol=1e-12, atol=1e-12
        )
        np.testing.assert_allclose(cal.posterior_weights, ref_w, rtol=1e-12, atol=1e-12)

        pp = posterior_predictive(
            node,
            ts=ts,
            initial_state=y0,
            parameter_name="rate",
            parameter_grid=grid,
            weights=ref_w,
        )
        stacked_ref = jnp.stack(ref_traj, axis=0)
        np.testing.assert_allclose(pp.trajectories, stacked_ref, rtol=1e-12, atol=1e-12)
        ref_mean = jnp.sum(stacked_ref * ref_w[:, None, None], axis=0)
        np.testing.assert_allclose(pp.mean, ref_mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            pp.lower,
            weighted_quantile(stacked_ref, ref_w, 0.05),
            rtol=1e-12,
            atol=1e-12,
        )

    for bad_grid in (jnp.array([]), jnp.ones((2, 2))):
        node = NeuralFODE(
            dynamics=_linear_decay,
            solver=PredictorCorrector(dt=dt_u, order=0.7),
        )
        with pytest.raises(ValueError, match="parameter_grid"):
            grid_calibrate_scalar(
                node,
                ts=ts_u,
                initial_state=y0,
                observations=jnp.zeros((len(ts_u), 2)),
                parameter_name="rate",
                parameter_grid=bad_grid,
            )
        with pytest.raises(ValueError, match="parameter_grid"):
            posterior_predictive(
                node,
                ts=ts_u,
                initial_state=y0,
                parameter_name="rate",
                parameter_grid=bad_grid,
                weights=jnp.ones((2,)),
            )


def test_simulate_stochastic_ensemble_contracts_and_parity(enable_x64):
    ts = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float32)
    dt = float(ts[1] - ts[0])
    solver = PredictorCorrector(dt=dt, order=0.75)
    params = {"rate": jnp.float32(0.5), "sigma": jnp.float32(0.2)}
    key = jax.random.PRNGKey(42)

    for y0, expected_shape in (
        (jnp.asarray(1.0, dtype=jnp.float32), (9, 16)),
        (jnp.array([1.0, -0.5], dtype=jnp.float32), (9, 16, 2)),
    ):
        ens = jax.jit(
            lambda k, state=y0: simulate_stochastic_ensemble(
                model=_linear_decay,
                diffusion=_const_diffusion,
                ts=ts,
                solver=solver,
                initial_state=state,
                params=params,
                rng_key=k,
                n_trajectories=16,
            ).latent_state
        )(key)
        assert ens.shape == expected_shape
        assert ens.dtype == jnp.float32

        keys = jax.random.split(key, 16)
        ref = jnp.stack(
            [
                simulate_stochastic(
                    model=_linear_decay,
                    diffusion=_const_diffusion,
                    ts=ts,
                    solver=solver,
                    initial_state=y0,
                    params=params,
                    rng_key=k_i,
                ).latent_state
                for k_i in keys
            ],
            axis=1,
        )
        np.testing.assert_allclose(ens, ref, rtol=1e-6, atol=1e-6)

    meta = simulate_stochastic_ensemble(
        model=_linear_decay,
        diffusion=_const_diffusion,
        ts=ts,
        solver=solver,
        initial_state=jnp.array([1.0], dtype=jnp.float32),
        params=params,
        rng_key=key,
        n_trajectories=128,
    )
    diag = meta.solver_info.diagnostics
    assert diag["n_trajectories"] == 128 and diag["ensemble_axis"] == 1
    assert diag["weight_evaluation"] == "direct"
    assert jnp.all(jnp.isfinite(meta.latent_state))
    assert float(jnp.var(meta.latent_state[-1, :, 0])) > 0.0

    for bad_n in (0, -3, True, 4.5):
        with pytest.raises(ValueError, match="n_trajectories"):
            simulate_stochastic_ensemble(
                model=_linear_decay,
                diffusion=_const_diffusion,
                ts=ts,
                solver=solver,
                initial_state=jnp.array([1.0], dtype=jnp.float32),
                params=params,
                rng_key=key,
                n_trajectories=bad_n,
            )

    with pytest.raises(TypeError):
        simulate_stochastic_ensemble(
            model=_linear_decay,
            diffusion=_const_diffusion,
            ts=ts,
            solver=ImplicitPredictorCorrector(dt=dt, order=0.75),
            initial_state=jnp.array([1.0], dtype=jnp.float32),
            params=params,
            rng_key=key,
            n_trajectories=8,
        )


def test_lazy_jax_import_new_exports_subprocess():
    code = """
import sys

class BlockJax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("Blocked eager jax import: " + fullname)

sys.meta_path.insert(0, BlockJax())
import hpfracc as hp
from hpfracc.prob import simulate_stochastic_ensemble
assert callable(simulate_stochastic_ensemble)
assert callable(hp.ops.caputo)
assert "jax" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


@pytest.mark.parametrize(
    ("method", "kernel"),
    [("scaled_tail", "l1"), ("scaled_tail", "gl"), ("legacy", "l1")],
)
def test_soe_pgd_reverse_grad_matches_jvp_f64(enable_x64, method, kernel):
    a0 = jnp.asarray(0.55, dtype=jnp.float64)
    for n_poles in (8, 10, 16):
        w = jnp.linspace(1.0, 2.0, n_poles, dtype=jnp.float64)

        def fn(a, weights=w, poles=n_poles):
            fit = _fit_soe(
                a,
                300,
                n_poles=poles,
                t_max=2.0,
                kernel=kernel,
                method=method,
                dtype=jnp.float64,
            )
            return jnp.sum(weights * fit.coefficients)

        grad_rev = jax.jit(jax.grad(fn))(a0)
        grad_jvp = jax.jit(lambda z, f=fn: jax.jvp(f, (z,), (jnp.ones_like(z),))[1])(
            a0
        )
        assert jnp.isfinite(grad_rev)
        np.testing.assert_allclose(grad_rev, grad_jvp, rtol=1e-10, atol=1e-10)

    for fit_method in ("scaled_tail", "legacy"):
        nan_coeffs = _fit_soe(
            jnp.asarray(jnp.nan, dtype=jnp.float64),
            16,
            n_poles=4,
            t_max=1.0,
            kernel="l1",
            method=fit_method,
            dtype=jnp.float64,
        ).coefficients
        assert bool(jnp.all(jnp.isnan(nan_coeffs)))


@pytest.mark.parametrize(
    ("method", "kernel"),
    [("scaled_tail", "l1"), ("scaled_tail", "gl"), ("legacy", "l1")],
)
def test_soe_pgd_reverse_grad_matches_jvp_f32(method, kernel):
    a0 = jnp.asarray(0.55, dtype=jnp.float32)
    for n_poles in (8, 10):
        w = jnp.linspace(1.0, 2.0, n_poles, dtype=jnp.float32)

        def fn(a, weights=w, poles=n_poles):
            fit = _fit_soe(
                a,
                300,
                n_poles=poles,
                t_max=2.0,
                kernel=kernel,
                method=method,
                dtype=jnp.float32,
            )
            return jnp.sum(weights * fit.coefficients)

        grad_eager = jax.grad(fn)(a0)
        grad_jit = jax.jit(jax.grad(fn))(a0)
        grad_jvp = jax.jit(lambda z, f=fn: jax.jvp(f, (z,), (jnp.ones_like(z),))[1])(
            a0
        )
        assert grad_eager.dtype == jnp.float32
        assert grad_jit.dtype == jnp.float32
        assert jnp.isfinite(grad_eager) and jnp.isfinite(grad_jit)
        np.testing.assert_allclose(grad_eager, grad_jvp, rtol=5e-4, atol=5e-4)
        np.testing.assert_allclose(grad_jit, grad_jvp, rtol=5e-4, atol=5e-4)
