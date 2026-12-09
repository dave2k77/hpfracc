"""Unit tests for Phase C Increment C1 (hp.brain and hp.observe)."""

from __future__ import annotations

import json
import math
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import hpfracc as hp  # noqa: E402 -- optional backend guard


def _mittag_leffler_one(alpha: float, z: jax.Array, terms: int = 120) -> jax.Array:
    total = jnp.zeros_like(z)
    for k in range(terms):
        total = total + (z**k) / math.gamma(alpha * k + 1.0)
    return total


def test_wilson_cowan_decoupled_analytic_mittag_leffler_and_fixed_point(
    enable_x64,
) -> None:
    node = hp.brain.FractionalWilsonCowan(
        c_ee=0.0,
        c_ei=0.0,
        c_ie=0.0,
        c_ii=0.0,
        r_e=0.0,
        r_i=0.0,
        coupling_strength=0.0,
        tau_e=1.5,
        tau_i=2.0,
        a_e=1.2,
        a_i=1.0,
        theta_e=2.0,
        theta_i=3.0,
        p_ext=2.4,
        q_ext=2.5,
    )
    e_star = 1.0 / (1.0 + math.exp(-node.a_e * (node.p_ext - node.theta_e)))
    i_star = 1.0 / (1.0 + math.exp(-node.a_i * (node.q_ext - node.theta_i)))

    eq_state = jnp.array([[e_star, i_star], [e_star, i_star]], dtype=jnp.float64)
    deriv_eq = node(jnp.asarray(0.0, dtype=jnp.float64), eq_state, {})
    np.testing.assert_allclose(deriv_eq, 0.0, atol=1e-14)

    alpha = 0.75
    ts = jnp.linspace(0.0, 2.0, 81, dtype=jnp.float64)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=alpha)
    e0, i0 = 0.15, 0.8
    y0 = jnp.array([[e0, i0], [0.9, 0.1]], dtype=jnp.float64)
    sim = hp.solvers.simulate(
        model=node, ts=ts, solver=solver, initial_state=y0, params={}
    )
    exact_e0 = e_star + (e0 - e_star) * _mittag_leffler_one(
        alpha, -(ts**alpha) / node.tau_e
    )
    exact_i0 = i_star + (i0 - i_star) * _mittag_leffler_one(
        alpha, -(ts**alpha) / node.tau_i
    )
    np.testing.assert_allclose(
        sim.latent_state[:, 0, 0], exact_e0, rtol=2e-3, atol=2e-3
    )
    np.testing.assert_allclose(
        sim.latent_state[:, 0, 1], exact_i0, rtol=2e-3, atol=2e-3
    )


def test_random_modular_connectome_properties_and_variants() -> None:
    key = jax.random.PRNGKey(13)
    conn = hp.brain.random_modular(
        16,
        n_modules=4,
        p_intra=0.85,
        p_inter=0.08,
        rng_key=key,
        symmetric=True,
        normalize="spectral_radius",
        target_spectral_radius=1.2,
    )
    assert conn.adjacency.shape == (16, 16)
    assert conn.adjacency.dtype == jnp.float32
    assert conn.module_ids.shape == (16,)
    assert np.isclose(conn.spectral_radius, 1.2, rtol=1e-4)
    np.testing.assert_allclose(np.diag(np.asarray(conn.adjacency)), 0.0, atol=1e-7)
    np.testing.assert_allclose(conn.adjacency, conn.adjacency.T, atol=1e-6)
    assert conn.diagnostics["intra_density"] > conn.diagnostics["inter_density"]
    assert "not biological, clinical" in conn.disclaimer.lower()
    json.dumps(conn.to_dict(), allow_nan=False)

    same = hp.brain.random_modular(
        16,
        n_modules=4,
        p_intra=0.85,
        p_inter=0.08,
        rng_key=key,
        target_spectral_radius=1.2,
    )
    diff = hp.brain.random_modular(
        16,
        n_modules=4,
        p_intra=0.85,
        p_inter=0.08,
        rng_key=jax.random.PRNGKey(14),
        target_spectral_radius=1.2,
    )
    np.testing.assert_allclose(conn.adjacency, same.adjacency)
    assert not jnp.allclose(conn.adjacency, diff.adjacency)

    row_conn = hp.brain.random_modular(
        8, n_modules=2, rng_key=key, symmetric=False, normalize="row_sum"
    )
    row_sums = np.sum(np.asarray(row_conn.adjacency), axis=1)
    assert np.all((np.isclose(row_sums, 1.0, atol=1e-5)) | (row_sums == 0.0))

    raw_conn = hp.brain.random_modular(8, n_modules=2, rng_key=key, normalize="none")
    assert raw_conn.diagnostics["normalize"] == "none"


def test_regime_jacobian_and_model_sensitivities(enable_x64) -> None:
    conn = hp.brain.random_modular(
        6,
        n_modules=2,
        p_intra=0.8,
        p_inter=0.2,
        rng_key=jax.random.PRNGKey(5),
        target_spectral_radius=1.0,
        dtype=jnp.float64,
    )
    node = hp.brain.FractionalWilsonCowan(connectivity=conn, p_ext=1.6)
    row_conn = hp.brain.random_modular(
        6,
        n_modules=2,
        p_intra=1.0,
        p_inter=0.2,
        rng_key=jax.random.PRNGKey(5),
        normalize="row_sum",
        dtype=jnp.float64,
    )
    node_eq = hp.brain.FractionalWilsonCowan(connectivity=row_conn)
    probe_state = jnp.full((6, 2), 0.2, dtype=jnp.float64)
    p_low = {
        **node_eq.default_params(dtype=jnp.float64),
        "g": jnp.asarray(0.0, dtype=jnp.float64),
        "p_ext": jnp.asarray(
            node_eq.theta_e - 0.2 * (node_eq.c_ee - node_eq.c_ei), dtype=jnp.float64
        ),
    }
    p_high = {
        **node_eq.default_params(dtype=jnp.float64),
        "g": jnp.asarray(2.0, dtype=jnp.float64),
        "p_ext": jnp.asarray(
            node_eq.theta_e - 0.2 * (node_eq.c_ee - node_eq.c_ei + 2.0),
            dtype=jnp.float64,
        ),
    }
    max_eig_low = float(
        jnp.max(
            jnp.real(
                np.linalg.eigvals(np.asarray(node_eq.jacobian(probe_state, p_low)))
            )
        )
    )
    max_eig_high = float(
        jnp.max(
            jnp.real(
                np.linalg.eigvals(np.asarray(node_eq.jacobian(probe_state, p_high)))
            )
        )
    )
    assert max_eig_high > max_eig_low + 0.5

    phantom = hp.brain.PhantomBrain(
        connectome=conn,
        node_model=node,
        observation=hp.observe.LinearLeadField.synthetic(
            4, 6, rng_key=jax.random.PRNGKey(1), dtype=jnp.float64
        ),
    )
    y0 = phantom.initial_state(e0=0.2, i0=0.1, dtype=jnp.float64)

    # Timestep refinement check
    ts_coarse = jnp.linspace(0.0, 0.8, 17, dtype=jnp.float64)
    ts_fine = jnp.linspace(0.0, 0.8, 33, dtype=jnp.float64)
    out_coarse = phantom.simulate(
        ts=ts_coarse,
        solver=hp.solvers.PredictorCorrector(dt=0.05, order=0.75),
        initial_state=y0,
    )
    out_fine = phantom.simulate(
        ts=ts_fine,
        solver=hp.solvers.PredictorCorrector(dt=0.025, order=0.75),
        initial_state=y0,
    )
    assert out_fine.observation is not None and out_coarse.observation is not None
    diff_dt = float(
        jnp.max(
            jnp.abs(
                out_coarse.observation.signals[-1] - out_fine.observation.signals[-1]
            )
        )
    )
    assert diff_dt < 0.05

    # Fractional order alpha and parameter p_ext sensitivity
    out_a1 = phantom.simulate(
        ts=ts_coarse,
        solver=hp.solvers.PredictorCorrector(dt=0.05, order=0.6),
        initial_state=y0,
    )
    out_a2 = phantom.simulate(
        ts=ts_coarse,
        solver=hp.solvers.PredictorCorrector(dt=0.05, order=0.9),
        initial_state=y0,
    )
    assert (
        float(
            jnp.max(
                jnp.abs(out_a1.simulation.latent_state - out_a2.simulation.latent_state)
            )
        )
        > 1e-2
    )

    out_p1 = phantom.simulate(
        ts=ts_coarse,
        solver=hp.solvers.PredictorCorrector(dt=0.05, order=0.75),
        initial_state=y0,
        params={"p_ext": 2.4},
    )
    assert (
        float(
            jnp.max(
                jnp.abs(
                    out_p1.simulation.latent_state - out_coarse.simulation.latent_state
                )
            )
        )
        > 1e-2
    )


def test_lead_field_precision_deterministic_probabilistic_and_phantom_runs(
    enable_x64,
) -> None:
    rng = np.random.default_rng(4)
    mat_f32 = rng.normal(size=(32, 64)).astype(np.float32)
    latent_f32 = rng.normal(size=(10, 64, 2)).astype(np.float32)
    lf = hp.observe.LinearLeadField(matrix=jnp.asarray(mat_f32))
    proj_f32 = lf(jnp.asarray(latent_f32))
    assert proj_f32.dtype == jnp.float32
    expected_f64 = latent_f32[:, :, 0].astype(np.float64) @ mat_f32.astype(np.float64).T
    np.testing.assert_allclose(proj_f32, expected_f64, rtol=2e-5, atol=2e-5)

    # Custom source_weights combining E and I states
    lf_weighted = hp.observe.LinearLeadField(
        matrix=jnp.asarray(mat_f32), source_weights=[0.7, -0.3]
    )
    proj_w = lf_weighted(jnp.asarray(latent_f32))
    assert proj_w.dtype == jnp.float32
    weighted_node = 0.7 * latent_f32[:, :, 0].astype(np.float64) - 0.3 * latent_f32[
        :, :, 1
    ].astype(np.float64)
    np.testing.assert_allclose(
        proj_w, weighted_node @ mat_f32.astype(np.float64).T, rtol=2e-5, atol=2e-5
    )

    # End-to-end deterministic and stochastic PhantomBrain runs (float32 preserved)
    conn = hp.brain.random_modular(6, n_modules=2, rng_key=jax.random.PRNGKey(2))
    node = hp.brain.FractionalWilsonCowan(connectivity=conn, coupling_strength=0.6)
    lead = hp.observe.LinearLeadField.synthetic(4, 6, rng_key=jax.random.PRNGKey(3))

    def const_diff(t, state, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return jnp.full_like(state, params.get("sigma", 0.05))

    phantom = hp.brain.PhantomBrain(
        connectome=conn,
        node_model=node,
        observation=lead,
        diffusion=const_diff,
    )
    ts = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float32)
    solver = hp.solvers.PredictorCorrector(
        dt=0.05, order=jnp.asarray(0.8, dtype=jnp.float32)
    )

    # Runnable directly via hp.solvers.simulate(model=phantom.dynamics, ...)
    direct_sim = hp.solvers.simulate(
        model=phantom.dynamics,
        ts=ts,
        solver=solver,
        initial_state=phantom.initial_state(),
        params={"g": jnp.asarray(0.5, dtype=jnp.float32)},
    )
    assert direct_sim.latent_state.shape == (9, 6, 2)
    assert direct_sim.latent_state.dtype == jnp.float32

    det_res = phantom.simulate(ts=ts, solver=solver)
    assert det_res.observation is not None
    assert det_res.observation.signals.shape == (9, 4)
    assert det_res.observation.signals.dtype == jnp.float32
    assert "not biological, clinical" in det_res.disclaimer.lower()
    assert "not biological, clinical" in det_res.observation.disclaimer.lower()
    json.dumps(det_res.to_dict(), allow_nan=False)

    k1 = jax.random.PRNGKey(9)
    stoch1 = phantom.simulate(
        ts=ts,
        solver=solver,
        params={"g": jnp.asarray(0.5, dtype=jnp.float32), "sigma": 0.05},
        rng_key=k1,
        stochastic=True,
        observation_mode="probabilistic",
        observation_noise_scale=0.02,
    )
    stoch2 = phantom.simulate(
        ts=ts,
        solver=solver,
        params={"g": jnp.asarray(0.5, dtype=jnp.float32), "sigma": 0.05},
        rng_key=k1,
        stochastic=True,
        observation_mode="probabilistic",
        observation_noise_scale=0.02,
    )
    stoch3 = phantom.simulate(
        ts=ts,
        solver=solver,
        params={"g": jnp.asarray(0.5, dtype=jnp.float32), "sigma": 0.05},
        rng_key=jax.random.PRNGKey(10),
        stochastic=True,
        observation_mode="probabilistic",
        observation_noise_scale=0.02,
    )
    assert stoch1.observation is not None and stoch2.observation is not None
    assert stoch1.simulation.latent_state.dtype == jnp.float32
    assert stoch1.observation.signals.dtype == jnp.float32
    np.testing.assert_allclose(stoch1.observation.signals, stoch2.observation.signals)
    assert not jnp.allclose(stoch1.observation.signals, stoch3.observation.signals)


def test_phantom_gradient_checks_against_finite_differences(enable_x64) -> None:
    conn = hp.brain.random_modular(
        4, n_modules=2, rng_key=jax.random.PRNGKey(0), dtype=jnp.float64
    )
    node = hp.brain.FractionalWilsonCowan(connectivity=conn)
    lead = hp.observe.LinearLeadField.synthetic(
        3, 4, rng_key=jax.random.PRNGKey(1), dtype=jnp.float64
    )
    phantom = hp.brain.PhantomBrain(connectome=conn, node_model=node, observation=lead)
    ts = jnp.linspace(0.0, 0.4, 9, dtype=jnp.float64)

    def objective(g, p_ext, alpha, y0):
        solver = hp.solvers.PredictorCorrector(dt=0.05, order=alpha)
        sim = hp.solvers.simulate(
            model=phantom.dynamics,
            ts=ts,
            solver=solver,
            initial_state=y0,
            params={"g": g, "p_ext": p_ext},
        )
        obs = lead(sim.latent_state)
        return jnp.mean(obs**2)

    g0 = jnp.asarray(0.7, dtype=jnp.float64)
    p0 = jnp.asarray(1.4, dtype=jnp.float64)
    a0 = jnp.asarray(0.75, dtype=jnp.float64)
    y0 = phantom.initial_state(e0=0.25, i0=0.15, dtype=jnp.float64)

    grads = jax.jit(jax.grad(objective, argnums=(0, 1, 2, 3)))(g0, p0, a0, y0)
    eps = 1e-6
    inputs = (g0, p0, a0)
    for idx in range(3):
        hi = list(inputs)
        lo = list(inputs)
        hi[idx] = inputs[idx] + eps
        lo[idx] = inputs[idx] - eps
        fd = (objective(*hi, y0) - objective(*lo, y0)) / (2.0 * eps)
        np.testing.assert_allclose(grads[idx], fd, rtol=1e-5, atol=1e-5)

    # Probe gradient along one initial-state component via finite difference
    unit = jnp.zeros_like(y0).at[0, 0].set(eps)
    fd_y = (objective(g0, p0, a0, y0 + unit) - objective(g0, p0, a0, y0 - unit)) / (
        2.0 * eps
    )
    np.testing.assert_allclose(grads[3][0, 0], fd_y, rtol=1e-5, atol=1e-5)


def test_phase_c1_validation_guards_and_lazy_jax_import() -> None:
    lf_small = hp.observe.LinearLeadField(matrix=[[1.0, 0.0]])
    conn_big = type("_BadSize", (), {})  # tested via real mismatched Connectome below
    del conn_big

    with pytest.raises(ValueError, match="n_nodes >= 2"):
        hp.brain.random_modular(1, n_modules=1, rng_key=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="tau_e"):
        hp.brain.FractionalWilsonCowan(tau_e=-1.0)
    with pytest.raises(ValueError, match="noise_scale"):
        hp.observe.run(
            jnp.zeros((5, 2, 2)), lf_small, mode="deterministic", noise_scale=0.1
        )
    with pytest.raises(ValueError, match="rng_key"):
        hp.observe.run(
            jnp.zeros((5, 2, 2)), lf_small, mode="probabilistic", noise_scale=0.1
        )

    conn4 = hp.brain.random_modular(4, n_modules=2, rng_key=jax.random.PRNGKey(0))
    with pytest.raises(ValueError, match="does not match"):
        hp.brain.PhantomBrain(
            connectome=conn4,
            node_model=hp.brain.FractionalWilsonCowan(connectivity=conn4),
            observation=lf_small,
        )

    code = """
import sys

class BlockJax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("Blocked eager jax import: " + fullname)

sys.meta_path.insert(0, BlockJax())
import hpfracc as hp

wc = hp.brain.FractionalWilsonCowan()
lf = hp.observe.LinearLeadField(matrix=[[1.0, -1.0], [0.5, 0.5]])
assert callable(wc) and callable(lf) and lf.n_channels == 2 and lf.n_nodes == 2
assert "not biological, clinical" in hp.brain.NON_CLINICAL_DISCLAIMER.lower()
assert "jax" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
