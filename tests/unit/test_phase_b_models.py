"""Unit tests for Phase B hp.nn models (NeuralFSDE, PINNs, GraphCoupledDynamics)."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import hpfracc as hp  # noqa: E402 -- optional backend guard
from hpfracc._backend import safe_pow as _safe_pow  # noqa: E402 -- internal helper


def _mittag_leffler_two(alpha: float, beta: float, z: jax.Array, terms: int = 120):
    total = jnp.zeros_like(z)
    for k in range(terms):
        total = total + z**k / math.gamma(alpha * k + beta)
    return total


def _analytic_fsde_variance(
    final_time: float, alpha: float, rate: float, sigma: float, n: int = 3000
) -> float:
    root_t = final_time**0.5
    du = root_t / n
    u = (jnp.arange(n) + 0.5) * du
    tau = u**2
    kernel = tau ** (alpha - 1.0) * _mittag_leffler_two(alpha, alpha, rate * tau**alpha)
    integrand = (kernel**2) * 2.0 * u
    return float(sigma**2 * jnp.sum(integrand) * du)


def _linear_vec_drift(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return params["rate"] * state


def _diag_vec_diffusion(t, state, params, *, rng_key=None, inputs=None):
    del t, state, rng_key, inputs
    return params["sigma"]


def test_neural_fsde_rejects_non_predictor_corrector() -> None:
    implicit = hp.solvers.ImplicitPredictorCorrector(dt=0.05, order=0.8)
    with pytest.raises(TypeError, match="PredictorCorrector"):
        hp.nn.NeuralFSDE(
            drift=_linear_vec_drift,
            diffusion=_diag_vec_diffusion,
            solver=implicit,
        )


def test_neural_fsde_2d_analytic_ensemble_mean_and_variance(enable_x64) -> None:
    alpha, final_time = 0.8, 0.8
    ts = jnp.linspace(0.0, final_time, 33, dtype=jnp.float64)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=alpha)
    model = hp.nn.NeuralFSDE(
        drift=_linear_vec_drift,
        diffusion=_diag_vec_diffusion,
        solver=solver,
    )
    rates = jnp.array([-0.6, -1.1], dtype=jnp.float64)
    sigmas = jnp.array([0.4, 0.25], dtype=jnp.float64)
    y0 = jnp.array([1.0, -0.5], dtype=jnp.float64)
    params = {"rate": rates, "sigma": sigmas}
    key = jax.random.PRNGKey(7)

    ens = model.ensemble(
        ts=ts,
        initial_state=y0,
        params=params,
        rng_key=key,
        n_trajectories=2500,
    )
    assert ens.latent_state.shape == (33, 2500, 2)

    det = hp.solvers.simulate(
        model=_linear_vec_drift,
        ts=ts,
        solver=solver,
        initial_state=y0,
        params=params,
    ).latent_state
    emp_mean = jnp.mean(ens.latent_state[-1], axis=0)
    emp_var = jnp.var(ens.latent_state[-1], axis=0)
    for idx in range(2):
        assert abs(float(emp_mean[idx] - det[-1, idx])) < 0.035
        analytic_var = _analytic_fsde_variance(
            final_time, alpha, float(rates[idx]), float(sigmas[idx])
        )
        assert 0.8 < float(emp_var[idx]) / analytic_var < 1.3

    single = model(
        ts=ts, initial_state=y0, params=params, rng_key=jax.random.split(key, 1)[0]
    )
    one_ens = model.ensemble(
        ts=ts, initial_state=y0, params=params, rng_key=key, n_trajectories=1
    )
    np.testing.assert_allclose(
        single.latent_state, one_ens.latent_state[:, 0], rtol=1e-12
    )

    observed_model = hp.nn.NeuralFSDE(
        drift=_linear_vec_drift,
        diffusion=_diag_vec_diffusion,
        solver=solver,
        observe=lambda states: 2.0 * states + 1.0,
    )
    obs_res = observed_model.ensemble(
        ts=ts, initial_state=y0, params=params, rng_key=key, n_trajectories=4
    )
    assert obs_res.observed is not None
    assert obs_res.observed.shape == (33, 4, 2)
    np.testing.assert_allclose(obs_res.observed, 2.0 * obs_res.latent_state + 1.0)


def test_neural_fsde_gradients_jit_f32_and_f64(enable_x64) -> None:
    ts_f32 = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float32)
    y0_f32 = jnp.asarray([1.0], dtype=jnp.float32)
    key = jax.random.PRNGKey(2)

    def obj_f32(init, rate, sigma, alpha):
        solver = hp.solvers.PredictorCorrector(dt=0.05, order=alpha)
        fsde = hp.nn.NeuralFSDE(
            drift=_linear_vec_drift, diffusion=_diag_vec_diffusion, solver=solver
        )
        res = fsde.ensemble(
            ts=ts_f32,
            initial_state=init,
            params={"rate": rate, "sigma": sigma},
            rng_key=key,
            n_trajectories=8,
        )
        return jnp.mean(res.latent_state**2)

    grads_f32 = jax.jit(jax.grad(obj_f32, argnums=(0, 1, 2, 3)))(
        y0_f32,
        jnp.asarray(-0.6, dtype=jnp.float32),
        jnp.asarray(0.2, dtype=jnp.float32),
        jnp.asarray(0.75, dtype=jnp.float32),
    )
    for g in grads_f32:
        assert g.dtype == jnp.float32
        assert jnp.all(jnp.isfinite(g))

    ts_f64 = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)
    y0_f64 = jnp.asarray([1.0], dtype=jnp.float64)

    def obj_f64(init, rate, sigma, alpha):
        solver = hp.solvers.PredictorCorrector(dt=0.05, order=alpha)
        fsde = hp.nn.NeuralFSDE(
            drift=_linear_vec_drift, diffusion=_diag_vec_diffusion, solver=solver
        )
        res = fsde.ensemble(
            ts=ts_f64,
            initial_state=init,
            params={"rate": rate, "sigma": sigma},
            rng_key=key,
            n_trajectories=8,
        )
        return jnp.mean(res.latent_state**2)

    inputs = (
        y0_f64,
        jnp.asarray(-0.6, dtype=jnp.float64),
        jnp.asarray(0.2, dtype=jnp.float64),
        jnp.asarray(0.75, dtype=jnp.float64),
    )
    grads_f64 = jax.jit(jax.grad(obj_f64, argnums=(0, 1, 2, 3)))(*inputs)
    eps = 1e-5
    for idx in range(4):
        hi = list(inputs)
        lo = list(inputs)
        hi[idx] = inputs[idx] + eps
        lo[idx] = inputs[idx] - eps
        fd = (obj_f64(*hi) - obj_f64(*lo)) / (2.0 * eps)
        np.testing.assert_allclose(grads_f64[idx], fd, rtol=1e-5, atol=1e-5)


def test_neural_fsde_synthetic_recovery_with_trainer(enable_x64) -> None:
    ts = jnp.linspace(0.0, 0.6, 25, dtype=jnp.float64)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=0.8)
    model = hp.nn.NeuralFSDE(
        drift=_linear_vec_drift, diffusion=_diag_vec_diffusion, solver=solver
    )
    y0 = jnp.asarray(1.0, dtype=jnp.float64)
    truth = {
        "rate": jnp.asarray(-0.9, dtype=jnp.float64),
        "sigma": jnp.asarray(0.35, dtype=jnp.float64),
    }
    ref = model.ensemble(
        ts=ts,
        initial_state=y0,
        params=truth,
        rng_key=jax.random.PRNGKey(0),
        n_trajectories=512,
    ).latent_state
    target_mean = jnp.mean(ref, axis=1)
    target_var = jnp.var(ref, axis=1)

    def loss_fn(params, step_key):
        return hp.train.ensemble_moment_loss(
            model,
            ts=ts,
            initial_state=y0,
            params=params,
            target_mean=target_mean,
            target_var=target_var,
            rng_key=step_key,
            n_trajectories=128,
            var_weight=2.0,
        )

    init_params = {
        "rate": jnp.asarray(-0.2, dtype=jnp.float64),
        "sigma": jnp.asarray(0.1, dtype=jnp.float64),
    }
    trainer = hp.train.Trainer(loss_fn, hp.train.adam(0.05), jit=True, stochastic=True)
    res = trainer.fit(init_params, n_steps=45, rng_key=jax.random.PRNGKey(3))
    assert res.loss_history[-1] < res.loss_history[0] * 0.1
    assert abs(float(res.params["rate"]) - (-0.9)) < 0.15
    assert abs(float(res.params["sigma"]) - 0.35) < 0.1


def test_caputo_residual_convergence_modes_and_initial_exclusion(enable_x64) -> None:
    alpha = 0.6

    def rhs_fn(t, y, params, *, rng_key=None, inputs=None):
        del y, rng_key, inputs
        return params["coeff"] * _safe_pow(t, 2.0 - alpha)

    params = {"coeff": jnp.asarray(2.0 / math.gamma(3.0 - alpha), dtype=jnp.float64)}

    errors = []
    for n in (33, 65, 129):
        ts = jnp.linspace(0.0, 1.0, n, dtype=jnp.float64)
        traj = ts**2
        res = hp.nn.caputo_residual(ts, traj, rhs_fn, params, order=alpha)
        errors.append(float(jnp.max(jnp.abs(res))))

    slope = math.log(errors[0] / errors[-1]) / math.log(4.0)
    assert slope > 1.35

    ts_u = jnp.linspace(0.0, 1.0, 65, dtype=jnp.float64)
    traj_u = ts_u**2
    res_full = hp.nn.caputo_residual(
        ts_u, traj_u, rhs_fn, params, order=alpha, dt=1.0 / 64.0
    )
    res_fft = hp.nn.caputo_residual(
        ts_u, traj_u, rhs_fn, params, order=alpha, history="fft"
    )
    res_soe = hp.nn.caputo_residual(
        ts_u,
        traj_u,
        rhs_fn,
        params,
        order=alpha,
        history="soe",
        soe_fit="scaled_tail",
        soe_poles=12,
    )
    np.testing.assert_allclose(res_fft, res_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res_soe, res_full, rtol=2e-3, atol=2e-3)

    # Nonuniform graded mesh via t=ts (dt=None): converges under refinement and
    # cuts origin-region error compared with uniform spacing.
    graded_errors = []
    for n_g in (33, 65, 129):
        s_g = jnp.linspace(0.0, 1.0, n_g, dtype=jnp.float64)
        ts_g = s_g**2
        r_g = hp.nn.caputo_residual(ts_g, ts_g**2, rhs_fn, params, order=alpha)
        graded_errors.append(float(jnp.max(jnp.abs(r_g))))
    assert graded_errors[-1] < graded_errors[0]
    res_graded = hp.nn.caputo_residual(
        jnp.linspace(0.0, 1.0, 65, dtype=jnp.float64) ** 2,
        jnp.linspace(0.0, 1.0, 65, dtype=jnp.float64) ** 4,
        rhs_fn,
        params,
        order=alpha,
    )
    assert float(jnp.max(jnp.abs(res_graded[:16]))) < float(
        jnp.max(jnp.abs(res_full[:16]))
    )

    # Nonzero dynamics at t0 = 0 demonstrates exclude_initial semantics.
    def decay_dyn(t, y, p, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return p["rate"] * y

    ones_traj = jnp.ones((17, 1), dtype=jnp.float64)
    res_ex = hp.nn.caputo_residual(
        jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64),
        ones_traj,
        decay_dyn,
        {"rate": jnp.asarray(-1.0, dtype=jnp.float64)},
        order=0.7,
        exclude_initial=True,
    )
    res_all = hp.nn.caputo_residual(
        jnp.linspace(0.0, 1.0, 17, dtype=jnp.float64),
        ones_traj,
        decay_dyn,
        {"rate": jnp.asarray(-1.0, dtype=jnp.float64)},
        order=0.7,
        exclude_initial=False,
    )
    assert res_ex.shape == (16, 1) and res_all.shape == (17, 1)
    assert float(res_all[0, 0]) == 1.0

    with pytest.raises(ValueError, match="length"):
        hp.nn.caputo_residual(ts_u, traj_u[:-1], rhs_fn, params, order=alpha)
    with pytest.raises(ValueError, match="residual_weight"):
        hp.nn.caputo_pinn_loss(
            ts_u, traj_u, rhs_fn, params, order=alpha, residual_weight=-1.0
        )


def test_pinn_loss_jit_grad_and_ansatz_recovery(enable_x64) -> None:
    ts = jnp.linspace(0.0, 1.0, 33, dtype=jnp.float64)
    dt = float(ts[1] - ts[0])
    alpha = 0.7

    def forced_dyn(t, y, params, *, rng_key=None, inputs=None):
        del t, rng_key
        return params["rate"] * y + inputs

    forcing = jnp.cos(2.0 * ts)[:, None]
    traj = jnp.stack((jnp.sin(ts),), axis=-1)

    def obj(p, ord_val):
        return hp.nn.caputo_pinn_loss(
            ts,
            traj,
            forced_dyn,
            p,
            order=ord_val,
            dt=dt,
            initial_condition=jnp.array([0.0], dtype=jnp.float64),
            observations=traj[::4],
            obs_indices=jnp.arange(0, 33, 4),
            inputs=forcing,
        )

    p0 = {"rate": jnp.asarray(-0.4, dtype=jnp.float64)}
    a0 = jnp.asarray(alpha, dtype=jnp.float64)
    gp, ga = jax.jit(jax.grad(obj, argnums=(0, 1)))(p0, a0)
    eps = 1e-6
    fd_r = (
        obj({"rate": p0["rate"] + eps}, a0) - obj({"rate": p0["rate"] - eps}, a0)
    ) / (2 * eps)
    fd_a = (obj(p0, a0 + eps) - obj(p0, a0 - eps)) / (2 * eps)
    np.testing.assert_allclose(gp["rate"], fd_r, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ga, fd_a, rtol=1e-6, atol=1e-6)

    # Recover linear FDE solution via power-series ansatz D^alpha y = -0.8 y, y(0)=1.
    def ansatz(t_grid, p):
        c0, c1, c2, c3, c4 = p["c"]
        t_pow1 = _safe_pow(t_grid, alpha)
        t_pow2 = _safe_pow(t_grid, 2.0 * alpha)
        t_pow3 = _safe_pow(t_grid, 3.0 * alpha)
        t_pow4 = _safe_pow(t_grid, 4.0 * alpha)
        return (c0 + c1 * t_pow1 + c2 * t_pow2 + c3 * t_pow3 + c4 * t_pow4)[:, None]

    def lin_dyn(t, y, p, *, rng_key=None, inputs=None):
        del t, p, rng_key, inputs
        return -0.8 * y

    def pinn_obj(p):
        return hp.nn.ansatz_pinn_loss(
            ansatz,
            ts,
            lin_dyn,
            p,
            order=alpha,
            dt=dt,
            initial_condition=jnp.array([1.0], dtype=jnp.float64),
            ic_weight=5.0,
        )

    solver = hp.solvers.PredictorCorrector(dt=dt, order=alpha)
    ref_traj = hp.solvers.simulate(
        model=lin_dyn,
        ts=ts,
        solver=solver,
        initial_state=jnp.array([1.0], dtype=jnp.float64),
        params={},
    ).latent_state
    trainer = hp.train.Trainer(pinn_obj, hp.train.adam(0.05), jit=True)
    result = trainer.fit({"c": jnp.zeros(5, dtype=jnp.float64)}, n_steps=350)
    assert result.loss_history[-1] < 5e-4
    recovered = ansatz(ts, result.params)
    np.testing.assert_allclose(recovered, ref_traj, rtol=1e-2, atol=1e-2)

    # Joint inverse+forward PINN: simultaneously recover unknown rate=-0.8
    # and y(t)=1-0.5t+0.3t^2.
    def y_exact_poly(t_grid):
        return (1.0 - 0.5 * t_grid + 0.3 * (t_grid**2))[:, None]

    poly_forcing = (
        (2.0 / math.gamma(3.0 - alpha)) * 0.3 * _safe_pow(ts, 2.0 - alpha)
        - (0.5 / math.gamma(2.0 - alpha)) * _safe_pow(ts, 1.0 - alpha)
        + 0.8 * y_exact_poly(ts)[:, 0]
    )[:, None]

    def poly_ansatz(t_grid, p):
        c0, c1, c2 = p["c"]
        return (c0 + c1 * t_grid + c2 * (t_grid**2))[:, None]

    def joint_loss(p):
        return hp.nn.ansatz_pinn_loss(
            poly_ansatz,
            ts,
            forced_dyn,
            p,
            order=alpha,
            dt=dt,
            initial_condition=jnp.array([1.0], dtype=jnp.float64),
            observations=y_exact_poly(ts)[::8],
            obs_indices=jnp.arange(0, 33, 8),
            inputs=poly_forcing,
            ic_weight=2.0,
            obs_weight=5.0,
        )

    joint_res = hp.train.Trainer(joint_loss, hp.train.adam(0.05), jit=True).fit(
        {
            "c": jnp.zeros(3, dtype=jnp.float64),
            "rate": jnp.asarray(-0.2, dtype=jnp.float64),
        },
        n_steps=400,
    )
    assert joint_res.loss_history[-1] < 1e-4
    assert abs(float(joint_res.params["rate"]) - (-0.8)) < 0.02
    np.testing.assert_allclose(
        poly_ansatz(ts, joint_res.params), y_exact_poly(ts), rtol=1e-2, atol=1e-2
    )


def test_graph_coupled_dynamics_analytic_modes_and_recovery(enable_x64) -> None:
    alpha, rate, kappa = 0.75, -0.5, 0.7

    def local_dyn(t, state, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return params["rate"] * state

    adj = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=jnp.float64)
    coupled = hp.nn.GraphCoupledDynamics(
        local_dynamics=local_dyn,
        connectivity=adj,
        coupling_param="kappa",
        mode="diffusive",
    )
    ts = jnp.linspace(0.0, 0.8, 41, dtype=jnp.float64)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=alpha)
    model = hp.nn.NeuralFODE(dynamics=coupled, solver=solver)
    y0 = jnp.array([1.4, 0.2], dtype=jnp.float64)
    params = {
        "rate": jnp.asarray(rate, dtype=jnp.float64),
        "kappa": jnp.asarray(kappa, dtype=jnp.float64),
    }
    traj = model(ts=ts, initial_state=y0, params=params).latent_state

    t_pow = ts**alpha
    expected_sum = float(y0[0] + y0[1]) * _mittag_leffler_two(alpha, 1.0, rate * t_pow)
    expected_diff = float(y0[0] - y0[1]) * _mittag_leffler_two(
        alpha, 1.0, (rate - 2.0 * kappa) * t_pow
    )
    np.testing.assert_allclose(
        traj[:, 0] + traj[:, 1], expected_sum, rtol=5e-3, atol=5e-3
    )
    np.testing.assert_allclose(
        traj[:, 0] - traj[:, 1], expected_diff, rtol=5e-3, atol=5e-3
    )

    # Normalized Laplacian handles isolated node safely without NaNs.
    adj_iso = jnp.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=jnp.float32
    )
    norm_dyn = hp.nn.GraphCoupledDynamics(
        local_dynamics=local_dyn,
        connectivity=adj_iso,
        coupling_strength=0.5,
        mode="normalized_laplacian",
        node_axis=1,
        coupling_fn=lambda s, p: s,
    )
    batch_state = jnp.array([[1.0, 2.0, 5.0], [0.0, 1.0, -3.0]], dtype=jnp.float32)
    out_iso = norm_dyn(
        jnp.asarray(0.0, dtype=jnp.float32),
        batch_state,
        {"rate": jnp.asarray(-0.5, dtype=jnp.float32)},
    )
    assert out_iso.dtype == jnp.float32
    assert out_iso.shape == (2, 3)
    assert jnp.all(jnp.isfinite(out_iso))
    # Node 2 is isolated: receives only local dynamics -0.5 * state[:, 2].
    np.testing.assert_allclose(out_iso[:, 2], -0.5 * batch_state[:, 2], rtol=1e-6)

    # Precision check for raw contraction in float32 vs float64 host reference.
    rng = np.random.default_rng(12)
    w_big = rng.normal(size=(32, 32)).astype(np.float32)
    s_big = rng.normal(size=(32, 8)).astype(np.float32)
    raw_dyn = hp.nn.GraphCoupledDynamics(
        local_dynamics=lambda t, s, p, *, rng_key=None, inputs=None: jnp.zeros_like(s),
        connectivity=jnp.asarray(w_big),
        coupling_strength=1.0,
        mode="raw",
    )
    got_f32 = raw_dyn(0.0, jnp.asarray(s_big), {})
    assert got_f32.dtype == jnp.float32
    np.testing.assert_allclose(
        got_f32,
        w_big.astype(np.float64) @ s_big.astype(np.float64),
        rtol=2e-5,
        atol=2e-5,
    )

    # Trainable connectivity_param + coupling_param gradients and recovery.
    train_dyn = hp.nn.GraphCoupledDynamics(
        local_dynamics=local_dyn,
        connectivity_param="adj",
        coupling_param="kappa",
        mode="diffusive",
    )
    train_model = hp.nn.NeuralFODE(dynamics=train_dyn, solver=solver)

    def recover_loss(p):
        return hp.nn.trajectory_mse(
            train_model, ts=ts, initial_state=y0, params=p, target=traj
        )

    p_init = {
        "rate": jnp.asarray(-0.5, dtype=jnp.float64),
        "adj": adj,
        "kappa": jnp.asarray(0.2, dtype=jnp.float64),
    }
    grads = jax.jit(jax.grad(recover_loss))(p_init)
    eps = 1e-6
    fd_k = (
        recover_loss({**p_init, "kappa": p_init["kappa"] + eps})
        - recover_loss({**p_init, "kappa": p_init["kappa"] - eps})
    ) / (2.0 * eps)
    np.testing.assert_allclose(grads["kappa"], fd_k, rtol=1e-5, atol=1e-5)

    fit_res = hp.train.Trainer(
        lambda k: recover_loss(
            {"rate": jnp.asarray(-0.5, dtype=jnp.float64), "adj": adj, "kappa": k}
        ),
        hp.train.adam(0.05),
    ).fit(jnp.asarray(0.2, dtype=jnp.float64), n_steps=40)
    assert abs(float(fit_res.params) - kappa) < 0.05

    with pytest.raises(ValueError, match="Unknown coupling mode"):
        hp.nn.GraphCoupledDynamics(
            local_dynamics=local_dyn, connectivity=adj, mode="bad"
        )
    with pytest.raises(ValueError, match="connectivity"):
        hp.nn.GraphCoupledDynamics(local_dynamics=local_dyn)


def test_phase_b_lazy_jax_import_subprocess() -> None:
    code = """
import sys

class BlockJax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("Blocked eager jax import: " + fullname)

sys.meta_path.insert(0, BlockJax())
import hpfracc as hp
from hpfracc.solvers import PredictorCorrector

solver = PredictorCorrector(dt=0.05, order=0.75)
dyn = lambda t, y, p, *, rng_key=None, inputs=None: -y
fsde = hp.nn.NeuralFSDE(drift=dyn, diffusion=dyn, solver=solver)
graph = hp.nn.GraphCoupledDynamics(local_dynamics=dyn, connectivity_param="adj")
trainer = hp.train.Trainer(
    lambda p: p,
    hp.train.adam(1e-2),
    callbacks=(
        hp.train.HistoryCallback(),
        hp.train.EarlyStopping(patience=3),
        hp.train.NaNGuardCallback(),
    ),
)
meta = hp.train.CheckpointMetadata(step=0)
assert callable(hp.nn.caputo_pinn_loss)
assert callable(hp.train.save_checkpoint)
assert callable(fsde) and callable(graph) and callable(trainer.fit)
assert meta.to_dict()["step"] == 0
assert "jax" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
