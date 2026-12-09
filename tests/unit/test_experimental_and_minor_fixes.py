"""Unit tests covering resolved experimental and minor core defects."""

from __future__ import annotations

import inspect
import json
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import hpfracc as hp
from hpfracc.nn import NeuralFODE, mse_loss, trajectory_mse
from hpfracc.ops import _special, kernels
from hpfracc.ops.analytic import caputo_power_law, riemann_liouville_power_law
from hpfracc.prob import (
    gaussian_log_likelihood,
    grid_calibrate_scalar,
    posterior_predictive,
    simulate_stochastic,
    weighted_quantile,
)
from hpfracc.solvers import (
    AdaptiveForcingQuadrature,
    AdaptivePredictorCorrector,
    BoundedForcing,
    ImplicitPredictorCorrector,
    NonUniformPredictorCorrector,
    PredictorCorrector,
    simulate,
)


def _linear_decay(t, state, params, *, rng_key=None, inputs=None):
    return -params["rate"] * state


def _unit_diffusion(t, state, params, *, rng_key=None, inputs=None):
    return params["sigma"] * jnp.ones_like(state)


def test_c_fnd_01_weighted_quantile_edge_cases_and_jit():
    # C-FND-01: float32 q=0.0 / q=1.0 across n=2..120 must avoid index overflow/NaN.
    for n in (2, 7, 17, 64, 120):
        values = jnp.linspace(-3.0, 5.0, n, dtype=jnp.float32)
        weights = jnp.linspace(0.2, 1.8, n, dtype=jnp.float32)
        q0 = weighted_quantile(values, weights, 0.0)
        q1 = weighted_quantile(values, weights, 1.0)
        assert jnp.isfinite(q0) and jnp.isfinite(q1)
        np.testing.assert_allclose(q0, float(values[0]), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(q1, float(values[-1]), rtol=1e-6, atol=1e-6)

    # Trailing zero weights must never pull q=1.0 to zero-weighted tail samples.
    trailing_vals = jnp.array([1.0, 4.0, 2.0, 100.0], dtype=jnp.float32)
    trailing_w = jnp.array([0.4, 0.6, 0.0, 0.0], dtype=jnp.float32)
    np.testing.assert_allclose(
        weighted_quantile(trailing_vals, trailing_w, 0.0), 1.0, atol=1e-6
    )
    np.testing.assert_allclose(
        weighted_quantile(trailing_vals, trailing_w, 1.0), 4.0, atol=1e-6
    )

    # Invalid weights or quantiles raise ValueError.
    with pytest.raises(ValueError):
        weighted_quantile(jnp.array([1.0, 2.0]), jnp.array([-0.1, 1.0]), 0.5)
    with pytest.raises(ValueError):
        weighted_quantile(jnp.array([1.0, 2.0]), jnp.array([0.0, 0.0]), 0.5)
    with pytest.raises(ValueError):
        weighted_quantile(jnp.array([1.0, 2.0]), jnp.array([jnp.nan, 1.0]), 0.5)
    with pytest.raises(ValueError):
        weighted_quantile(jnp.array([1.0, 2.0]), jnp.array([0.5, 0.5]), 1.1)
    with pytest.raises(ValueError):
        weighted_quantile(jnp.array([1.0, 2.0]), jnp.array([0.5, 0.5]), True)

    jitted = jax.jit(lambda v, w: weighted_quantile(v, w, 0.5))
    np.testing.assert_allclose(
        jitted(
            jnp.array([1.0, 3.0, 2.0], dtype=jnp.float32),
            jnp.array([0.25, 0.25, 0.5], dtype=jnp.float32),
        ),
        2.0,
        atol=1e-6,
    )


def test_c_fnd_02_posterior_predictive_direct_weights_and_validation(enable_x64):
    ts = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)
    dt = float(ts[1] - ts[0])
    model = NeuralFODE(
        dynamics=_linear_decay,
        solver=PredictorCorrector(dt=dt, order=0.8),
    )
    y0 = jnp.array([1.0], dtype=jnp.float64)
    grid = jnp.array([0.5, 1.0, 1.5], dtype=jnp.float64)

    # Extreme scaled weights match canonical weights without log-domain under/overflow.
    base = jnp.array([0.1, 0.3, 0.6], dtype=jnp.float64)
    ref = posterior_predictive(
        model,
        ts=ts,
        initial_state=y0,
        parameter_name="rate",
        parameter_grid=grid,
        weights=base,
    )
    for factor in (1e-30, 1e30):
        res = posterior_predictive(
            model,
            ts=ts,
            initial_state=y0,
            parameter_name="rate",
            parameter_grid=grid,
            weights=base * factor,
        )
        np.testing.assert_allclose(res.mean, ref.mean, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(res.weights, base, rtol=1e-12, atol=1e-12)

    for bad_w in (
        jnp.array([-0.1, 0.5, 0.6]),
        jnp.array([0.0, 0.0, 0.0]),
        jnp.array([jnp.nan, 0.5, 0.5]),
    ):
        with pytest.raises(ValueError):
            posterior_predictive(
                model,
                ts=ts,
                initial_state=y0,
                parameter_name="rate",
                parameter_grid=grid,
                weights=bad_w,
            )


def test_c_fnd_03_04_05_08_simulate_stochastic_contracts(enable_x64):
    ts32 = jnp.linspace(0.0, 0.5, 21, dtype=jnp.float32)
    dt32 = float(ts32[1] - ts32[0])
    y0_32 = jnp.array([1.0, -0.5], dtype=jnp.float32)
    params32 = {
        "rate": jnp.asarray(0.4, dtype=jnp.float32),
        "sigma": jnp.asarray(0.1, dtype=jnp.float32),
    }
    key = jax.random.PRNGKey(0)

    # C-FND-04: preserves float32 even when enable_x64=True; C-FND-03: stable extremes.
    for alpha in (0.5005, 0.75, 0.999):
        res = simulate_stochastic(
            model=_linear_decay,
            diffusion=_unit_diffusion,
            ts=ts32,
            solver=PredictorCorrector(dt=dt32, order=alpha),
            initial_state=y0_32,
            params=params32,
            rng_key=key,
        )
        assert res.latent_state.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(res.latent_state))
        assert res.solver_info.diagnostics.get("weight_evaluation") == "direct"
        assert any("variance bias" in w.lower() for w in res.solver_info.warnings)

    # C-FND-05: rejects non-PredictorCorrector solvers with TypeError.
    for bad_solver in (
        ImplicitPredictorCorrector(dt=dt32, order=0.8),
        NonUniformPredictorCorrector(order=0.8),
        AdaptivePredictorCorrector(order=0.8),
    ):
        with pytest.raises(TypeError):
            simulate_stochastic(
                model=_linear_decay,
                diffusion=_unit_diffusion,
                ts=ts32,
                solver=bad_solver,
                initial_state=y0_32,
                params=params32,
                rng_key=key,
            )

    # C-FND-08b: tracer-safe alpha gradient for alpha > 0.5.
    ts64 = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)
    dt64 = 0.05

    def loss_alpha(alpha_val):
        sim = simulate_stochastic(
            model=_linear_decay,
            diffusion=_unit_diffusion,
            ts=ts64,
            solver=PredictorCorrector(dt=dt64, order=alpha_val),
            initial_state=jnp.array([1.0], dtype=jnp.float64),
            params={"rate": 0.4, "sigma": 0.1},
            rng_key=key,
        )
        return jnp.sum(sim.latent_state**2)

    grad_a = jax.grad(loss_alpha)(0.75)
    assert jnp.isfinite(grad_a)
    eps = 1e-5
    fd_a = (loss_alpha(0.75 + eps) - loss_alpha(0.75 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(grad_a, fd_a, rtol=1e-6, atol=1e-6)


def test_c_fnd_06_neural_fode_variants_and_shape_guards():
    ts_u = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float32)
    dt_u = float(ts_u[1] - ts_u[0])
    ts_nu = jnp.array([0.0, 0.05, 0.15, 0.3, 0.5], dtype=jnp.float32)
    y0 = jnp.array([1.0], dtype=jnp.float32)
    params = {"rate": 0.5}

    for solver, ts in (
        (PredictorCorrector(dt=dt_u, order=0.7), ts_u),
        (ImplicitPredictorCorrector(dt=dt_u, order=0.7), ts_u),
        (NonUniformPredictorCorrector(order=0.7), ts_nu),
    ):
        node = NeuralFODE(dynamics=_linear_decay, solver=solver)
        sim = node(ts=ts, initial_state=y0, params=params)
        assert jnp.all(jnp.isfinite(sim.latent_state))
        loss = trajectory_mse(
            node,
            ts=ts,
            initial_state=y0,
            params=params,
            target=jnp.zeros_like(sim.latent_state),
        )
        assert jnp.isfinite(loss)

    with pytest.raises(ValueError):
        mse_loss(jnp.zeros((3, 2)), jnp.zeros((3, 3)))

    adaptive_node = NeuralFODE(
        dynamics=_linear_decay,
        solver=AdaptivePredictorCorrector(order=0.7),
    )
    with pytest.raises(ValueError, match="adaptive"):
        trajectory_mse(
            adaptive_node,
            ts=jnp.array([0.0, 0.4], dtype=jnp.float32),
            initial_state=y0,
            params=params,
            target=jnp.zeros((2, 1), dtype=jnp.float32),
        )


def test_c_fnd_07_09_calibration_and_provenance_serialization(enable_x64):
    pred = jnp.array([1.0, 2.0, 3.0], dtype=jnp.float64)
    obs = jnp.array([1.1, 1.8, 3.2], dtype=jnp.float64)

    with pytest.raises(ValueError):
        gaussian_log_likelihood(pred, jnp.array([1.0, 2.0]), noise_scale=0.5)

    def nll(scale):
        return gaussian_log_likelihood(pred, obs, noise_scale=scale)

    g_scale = jax.grad(nll)(0.4)
    eps = 1e-6
    fd_scale = (nll(0.4 + eps) - nll(0.4 - eps)) / (2.0 * eps)
    np.testing.assert_allclose(g_scale, fd_scale, rtol=1e-7, atol=1e-7)

    ts = jnp.linspace(0.0, 0.3, 7, dtype=jnp.float64)
    dt = float(ts[1] - ts[0])
    model = NeuralFODE(
        dynamics=_linear_decay,
        solver=PredictorCorrector(dt=dt, order=0.8),
    )
    y0 = jnp.array([1.0], dtype=jnp.float64)
    grid = jnp.array([0.3, 0.6, 0.9], dtype=jnp.float64)
    obs_traj = model(ts=ts, initial_state=y0, params={"rate": 0.6}).latent_state
    cal = grid_calibrate_scalar(
        model,
        ts=ts,
        initial_state=y0,
        observations=obs_traj,
        parameter_name="rate",
        parameter_grid=grid,
        noise_scale=0.1,
    )
    pp = posterior_predictive(
        model,
        ts=ts,
        initial_state=y0,
        parameter_name="rate",
        parameter_grid=grid,
        weights=cal.posterior_weights,
    )
    assert cal.metadata.package_version == hp.__version__
    assert pp.metadata.package_version == hp.__version__
    json.dumps(cal.to_dict())
    json.dumps(pp.to_dict())

    # C-FND-09: OperatorInfo and SolverInfo coerce JAX arrays cleanly.
    op_res = hp.ops.caputo(
        jnp.linspace(0.0, 1.0, 5, dtype=jnp.float32)[:, None] * jnp.ones((1, 2)),
        dt=jnp.float32(0.1),
        order=jnp.array([0.4, 0.6], dtype=jnp.float32),
        return_info=True,
    )
    op_dict = op_res.operator_info.to_dict()
    assert isinstance(op_dict["dt"], float)
    assert all(isinstance(v, float) for v in op_dict["fractional_order"])
    json.dumps(op_dict)

    sim_res = simulate(
        model=_linear_decay,
        ts=ts,
        solver=PredictorCorrector(dt=dt, order=0.8),
        initial_state=y0,
        params={"rate": 0.6},
    )
    json.dumps(sim_res.solver_info.to_dict())


def test_op_f05_f07_f08_operator_diagnostics_cleanup_and_edges(enable_x64):
    # OP-F07: removed aliases / dead SOE fallback.
    assert not hasattr(hp.ops, "_fft_history_convolution")
    assert not hasattr(hp.ops, "_full_history_convolution")
    assert not hasattr(kernels, "_soe_convolution")

    # OP-F05: OperatorInfo.method and diagnostics are method-specific.
    x = jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64)
    seen_methods: set[str] = set()
    for hist, extra_kw in (
        ("full", {}),
        ("fft", {}),
        ("short_memory", {"window_steps": 4}),
        ("soe", {"soe_poles": 6, "soe_fit": "scaled_tail"}),
    ):
        res = hp.ops.caputo(
            x, dt=0.05, order=0.5, history=hist, return_info=True, **extra_kw
        )
        seen_methods.add(res.operator_info.method)
        diag = res.operator_info.diagnostics
        if hist in ("full", "fft"):
            assert "window_steps" not in diag and "soe_poles" not in diag
        elif hist == "short_memory":
            assert diag["window_steps"] == 4 and "soe_poles" not in diag
        else:
            assert diag["soe_poles"] == 6 and "window_steps" not in diag
    assert len(seen_methods) == 4

    # OP-F08a: high power >= 171.0 avoids math.gamma OverflowError.
    cap_hi = caputo_power_law(jnp.array([1.0]), order=0.5, power=171.0)
    rl_hi = riemann_liouville_power_law(jnp.array([1.0]), order=0.5, power=171.0)
    assert jnp.all(jnp.isfinite(cap_hi)) and jnp.all(jnp.isfinite(rl_hi))

    # OP-F08b: n=1 caputo emits float dtype for ints and preserves NaN.
    int_out = hp.ops.caputo(jnp.array([[1, 2]], dtype=jnp.int32), dt=0.1, order=0.5)
    assert jnp.issubdtype(int_out.dtype, jnp.floating)
    nan_out = hp.ops.caputo(jnp.array([jnp.nan], dtype=jnp.float64), dt=0.1, order=0.5)
    assert jnp.isnan(nan_out[0])

    # OP-F08c: reject bool / non-integer window_steps while keeping int<=0 clamp to 1.
    with pytest.raises(ValueError):
        hp.ops.caputo(x, dt=0.05, order=0.5, history="short_memory", window_steps=True)
    with pytest.raises(ValueError):
        hp.ops.caputo(x, dt=0.05, order=0.5, history="short_memory", window_steps=1.5)
    clamped = hp.ops.caputo(
        x, dt=0.05, order=0.5, history="short_memory", window_steps=0
    )
    w1 = hp.ops.caputo(x, dt=0.05, order=0.5, history="short_memory", window_steps=1)
    np.testing.assert_allclose(clamped, w1)

    # OP-F08d: _rgamma1p uses float64 nearest 1 - gamma and gives exact d/da at 0.
    assert "0.42278433509846714" in inspect.getsource(_special._rgamma1p)
    np.testing.assert_allclose(
        jax.grad(_special._rgamma1p)(jnp.float64(0.0)),
        0.5772156649015329,
        rtol=0.0,
        atol=1e-15,
    )


def test_sol_03_to_06_solver_validation_and_edge_cases(enable_x64):
    # SOL-03: adaptive solver and n_time==1 uniform solver pass static inputs intact.
    seen_shapes: list[tuple[int, ...]] = []

    def input_probe(t, state, params, *, rng_key=None, inputs=None):
        seen_shapes.append(tuple(inputs.shape))
        return -params["rate"] * state + inputs[0, 0]

    for static_shape in ((1, 2), (2, 2)):
        seen_shapes.clear()
        inp = jnp.ones(static_shape, dtype=jnp.float64) * 0.25
        res_a = simulate(
            model=input_probe,
            ts=jnp.array([0.0, 0.2], dtype=jnp.float64),
            solver=AdaptivePredictorCorrector(order=0.7),
            initial_state=jnp.array([1.0], dtype=jnp.float64),
            params={"rate": 0.5},
            inputs=inp,
        )
        assert jnp.all(jnp.isfinite(res_a.latent_state))
        assert all(s == static_shape for s in seen_shapes)

    seen_shapes.clear()
    res_1 = simulate(
        model=input_probe,
        ts=jnp.array([0.0], dtype=jnp.float64),
        solver=PredictorCorrector(dt=0.1, order=0.7),
        initial_state=jnp.array([1.0], dtype=jnp.float64),
        params={"rate": 0.5},
        inputs=jnp.ones((2, 2), dtype=jnp.float64),
    )
    assert res_1.latent_state.shape == (1, 1)
    assert bool(seen_shapes) and all(s == (2, 2) for s in seen_shapes)

    # SOL-04: BoundedForcing uses _history_dot inside adaptive forcing quadrature.
    ts_bf = jnp.array([0.0, 0.5], dtype=jnp.float64)
    bf_res = simulate(
        model=BoundedForcing(
            forcing=lambda t, params, *, rng_key=None, inputs=None: t * t,
            curvature_bound=2.0,
        ),
        ts=ts_bf,
        solver=AdaptiveForcingQuadrature(
            order=0.7, atol=1e-4, rtol=0.0, first_step=0.25, max_steps=64
        ),
        initial_state=jnp.asarray(0.0, dtype=jnp.float64),
        params={},
    )
    assert jnp.all(jnp.isfinite(bf_res.latent_state))

    # SOL-05: NonUniform / Adaptive weights remain finite near extreme orders.
    ts_nu = jnp.array([0.0, 0.05, 0.15, 0.3], dtype=jnp.float64)
    for alpha in (1e-4, 1.0 - 1e-4):
        nu = simulate(
            model=_linear_decay,
            ts=ts_nu,
            solver=NonUniformPredictorCorrector(order=alpha),
            initial_state=jnp.array([1.0], dtype=jnp.float64),
            params={"rate": 0.3},
        )
        assert jnp.all(jnp.isfinite(nu.latent_state))

    # SOL-06a,b,c,d: guards, empty state, bool grid, float64 history preservation.
    ts_u = jnp.linspace(0.0, 0.5, 11, dtype=jnp.float64)
    dt_u = float(ts_u[1] - ts_u[0])
    with pytest.raises(ValueError):
        ImplicitPredictorCorrector(dt=dt_u, order=0.7, newton_iterations=True)
    with pytest.raises(ValueError):
        ImplicitPredictorCorrector(dt=dt_u, order=0.7, newton_iterations=2.5)
    with pytest.raises(ValueError):
        AdaptivePredictorCorrector(order=0.7, max_steps=False)
    with pytest.raises(ValueError):
        AdaptivePredictorCorrector(order=0.7, max_steps=10.5)

    empty_res = simulate(
        model=_linear_decay,
        ts=ts_u,
        solver=ImplicitPredictorCorrector(dt=dt_u, order=0.7),
        initial_state=jnp.zeros((0,), dtype=jnp.float64),
        params={"rate": 0.5},
    )
    assert empty_res.latent_state.shape == (len(ts_u), 0)

    with pytest.raises(ValueError):
        simulate(
            model=_linear_decay,
            ts=jnp.array([False, True]),
            solver=PredictorCorrector(dt=1.0, order=0.7),
            initial_state=jnp.array([1.0], dtype=jnp.float64),
            params={"rate": 0.5},
        )

    def rhs_f32(t, state, params, *, rng_key=None, inputs=None):
        return jnp.asarray(-0.5 * state, dtype=jnp.float32)

    promoted = simulate(
        model=rhs_f32,
        ts=ts_u,
        solver=PredictorCorrector(dt=dt_u, order=0.7),
        initial_state=jnp.array([1.0], dtype=jnp.float64),
        params={},
    )
    assert promoted.latent_state.dtype == jnp.float64


def test_lazy_jax_import_subprocess():
    code = """
import sys

class BlockJax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("Blocked eager jax import: " + fullname)

sys.meta_path.insert(0, BlockJax())
import hpfracc as hp
import hpfracc._backend
import hpfracc.ops
import hpfracc.solvers
import hpfracc.prob
import hpfracc.nn
assert "jax" not in sys.modules
assert hp.__version__
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
