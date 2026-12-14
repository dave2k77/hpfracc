"""Unit tests for hpfracc v0.2.0 Milestone 1 controlled stochastic and SOE modules."""

from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

import hpfracc as hp
from hpfracc.observe import AffineObservationMap, TwoStageSynapticFilter
from hpfracc.prob import (
    InnovationSpec,
    SmoothBasisSchedule,
    as_blackjax_logdensity,
    fit_soe_resolvent,
    resolvent_kernel_reference,
    sample_blackjax_nuts,
    sample_student_t,
    sample_symmetric_alpha_stable,
    simulate_soe_resolvent_fsde,
    simulate_volterra_fsde,
    soe_resolvent_lalpha_error,
    validate_fractional_levy_admissibility,
)


def _mp_ml1(beta: float, z: float) -> float:
    import mpmath as mp

    mp.mp.dps = 120
    b = mp.mpf(beta)
    val = mp.mpf(z)
    total = mp.mpf(0)
    for k in range(1200):
        term = (val**k) / mp.gamma(b * k + 1)
        total += term
        if k > 20 and abs(term) < mp.mpf("1e-80") * max(mp.mpf(1), abs(total)):
            break
    return float(total)


def _mp_resolvent(t: float, beta: float, damping: float) -> float:
    import mpmath as mp

    mp.mp.dps = 200
    t_m = mp.mpf(t)
    b_m = mp.mpf(beta)
    z = mp.mpf(damping) * (t_m**b_m)
    total = mp.mpf(0)
    for k in range(3000):
        term = ((-z) ** k) / mp.gamma(b_m * (k + 1))
        total += term
        if k > 25 and abs(term) < mp.mpf("1e-120") * max(mp.mpf(1), abs(total)):
            break
    return float((t_m ** (b_m - 1)) * total)


def test_admissibility_checks_boundary_and_rejects_inadmissible() -> None:
    validate_fractional_levy_admissibility(0.7, 1.6)  # 0.7 > 1 - 1/1.6 = 0.375
    validate_fractional_levy_admissibility(
        1.0, 1.25
    )  # integer branch always admissible
    validate_fractional_levy_admissibility(0.55, 2.0)

    with pytest.raises(ValueError, match="integrability"):
        validate_fractional_levy_admissibility(0.5, 2.0)
    with pytest.raises(ValueError, match="integrability"):
        validate_fractional_levy_admissibility(0.375, 1.6)
    with pytest.raises(ValueError, match="tail_index"):
        validate_fractional_levy_admissibility(0.8, 1.0)
    with pytest.raises(ValueError, match="fractional order"):
        validate_fractional_levy_admissibility(1.05, 1.8)


@pytest.mark.parametrize("tail_index", [1.3, 1.6, 1.9, 2.0])
def test_cms_alpha_stable_ecf_and_gradients(enable_x64, tail_index: float) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    scale = 0.85
    draws = sample_symmetric_alpha_stable(
        jax.random.PRNGKey(101),
        (60_000,),
        tail_index=tail_index,
        scale=scale,
        dtype=jnp.float64,
    )
    for u in (0.3, 0.7, 1.2):
        ecf_real = float(jnp.mean(jnp.cos(u * draws)))
        ecf_imag = float(jnp.mean(jnp.sin(u * draws)))
        exact = math.exp(-(abs(scale * u) ** tail_index))
        assert abs(ecf_real - exact) < 0.015
        assert abs(ecf_imag) < 0.015

    if tail_index == 2.0:
        # S_2(scale, 0, 0) has cf exp(-scale^2 u^2) => variance 2 * scale^2.
        sample_var = float(jnp.var(draws))
        assert abs(sample_var - 2.0 * scale**2) < 0.04

    def smooth_stat(a: jax.Array, s: jax.Array) -> jax.Array:
        z = sample_symmetric_alpha_stable(
            jax.random.PRNGKey(9),
            (64,),
            tail_index=a,
            scale=s,
            dtype=jnp.float64,
        )
        return jnp.mean(jnp.tanh(0.4 * z) ** 2)

    g_alpha, g_scale = jax.grad(smooth_stat, argnums=(0, 1))(
        jnp.asarray(1.6, dtype=jnp.float64),
        jnp.asarray(0.9, dtype=jnp.float64),
    )
    eps = 1e-6
    fd_alpha = (
        smooth_stat(jnp.asarray(1.6 + eps), jnp.asarray(0.9))
        - smooth_stat(jnp.asarray(1.6 - eps), jnp.asarray(0.9))
    ) / (2.0 * eps)
    fd_scale = (
        smooth_stat(jnp.asarray(1.6), jnp.asarray(0.9 + eps))
        - smooth_stat(jnp.asarray(1.6), jnp.asarray(0.9 - eps))
    ) / (2.0 * eps)
    assert jnp.isfinite(g_alpha) and jnp.isfinite(g_scale)
    assert abs(float(g_alpha - fd_alpha)) < 1e-5
    assert abs(float(g_scale - fd_scale)) < 1e-5


def test_student_t_sampling_variance_normalization_and_validation(enable_x64) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    df = 5.0
    scale = 1.2
    raw = sample_student_t(
        jax.random.PRNGKey(3), (50_000,), df=df, scale=scale, normalize_variance=False
    )
    normed = sample_student_t(
        jax.random.PRNGKey(3), (50_000,), df=df, scale=scale, normalize_variance=True
    )
    assert abs(float(jnp.var(raw)) - scale**2 * (df / (df - 2.0))) < 0.12
    assert abs(float(jnp.var(normed)) - scale**2) < 0.06

    with pytest.raises(ValueError, match="df > 2"):
        sample_student_t(jax.random.PRNGKey(4), (32,), df=2.0, normalize_variance=True)
    with pytest.raises(ValueError, match="df > 2"):
        InnovationSpec(family="student_t", df=1.8, normalize_variance=True)


def test_volterra_fsde_exact_limits_and_schedule_gradients(enable_x64) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    dt = 0.05
    ts = jnp.arange(65, dtype=jnp.float64) * dt

    # 1. Exact zero-damping constant trajectory for nonzero X_0 and 0 < order < 1.
    const_res = simulate_volterra_fsde(
        ts=ts, dt=dt, order=0.68, damping=0.0, forcing_scale=0.0, initial_state=1.75
    )
    np.testing.assert_allclose(
        np.asarray(const_res.latent_state), 1.75, atol=1e-13, rtol=0.0
    )

    # 2. Exact integer branch (order=1.0) matches scalar backward-Euler reference.
    lam_sched = SmoothBasisSchedule(intercept=-0.5, coeffs=(0.3, -0.15), basis="cosine")
    sig_sched = SmoothBasisSchedule(intercept=-0.7, coeffs=(0.4,), basis="legendre")
    inc = jax.random.normal(
        jax.random.PRNGKey(12), (64,), dtype=jnp.float64
    ) * math.sqrt(dt)
    int_res = simulate_volterra_fsde(
        ts=ts,
        dt=dt,
        order=1.0,
        damping=lam_sched,
        forcing_scale=sig_sched,
        initial_state=0.9,
        increments=inc,
    )
    lam_np = np.asarray(lam_sched(ts))
    sig_np = np.asarray(sig_sched(ts))
    ref = np.zeros(65, dtype=np.float64)
    ref[0] = 0.9
    for n in range(1, 65):
        ref[n] = (ref[n - 1] + sig_np[n] * float(inc[n - 1])) / (1.0 + lam_np[n] * dt)
    np.testing.assert_allclose(
        np.asarray(int_res.latent_state), ref, atol=1e-14, rtol=1e-14
    )

    # 3. Deterministic fractional relaxation converges toward Mittag-Leffler kernel.
    errors = []
    for steps in (40, 160):
        h_val = 2.0 / steps
        grid = jnp.arange(steps + 1, dtype=jnp.float64) * h_val
        res = simulate_volterra_fsde(
            ts=grid,
            dt=h_val,
            order=0.72,
            damping=0.8,
            forcing_scale=0.0,
            initial_state=1.2,
        )
        exact_end = 1.2 * _mp_ml1(0.72, -0.8 * (2.0**0.72))
        errors.append(abs(float(res.latent_state[-1]) - exact_end))
    assert errors[1] < errors[0] / 3.0

    # 4. Inadmissible Caputo-Levy combination fails fast.
    with pytest.raises(ValueError, match="integrability"):
        simulate_volterra_fsde(
            ts=ts,
            dt=dt,
            order=0.35,
            damping=0.4,
            forcing_scale=0.5,
            innovation=InnovationSpec(family="alpha_stable", tail_index=1.6),
            rng_key=jax.random.PRNGKey(1),
        )

    # 5. JIT + vmap + jax.grad through SmoothBasisSchedule and fractional order.
    fixed_levy = InnovationSpec("alpha_stable", tail_index=1.6).sample_increments(
        jax.random.PRNGKey(21), (32,), dt, dtype=jnp.float64
    )
    ts_short = jnp.arange(33, dtype=jnp.float64) * dt

    @jax.jit
    def objective(theta: jax.Array) -> jax.Array:
        beta, b_sig, b_lam = theta[0], theta[1], theta[2]
        res = simulate_volterra_fsde(
            ts=ts_short,
            dt=dt,
            order=beta,
            damping=SmoothBasisSchedule(
                intercept=-0.8, coeffs=(b_lam,), basis="cosine"
            ),
            forcing_scale=SmoothBasisSchedule(
                intercept=-0.5, coeffs=(b_sig,), basis="cosine"
            ),
            initial_state=0.4,
            innovation=InnovationSpec(family="alpha_stable", tail_index=1.6),
            increments=fixed_levy,
        )
        return jnp.mean(jnp.tanh(res.latent_state) ** 2)

    theta0 = jnp.asarray([0.78, 0.35, -0.25], dtype=jnp.float64)
    grad_ad = jax.grad(objective)(theta0)
    eps = 1e-6
    grad_fd = []
    for k in range(3):
        shift = jnp.zeros(3, dtype=jnp.float64).at[k].set(eps)
        grad_fd.append(
            float((objective(theta0 + shift) - objective(theta0 - shift)) / (2.0 * eps))
        )
    assert jnp.all(jnp.isfinite(grad_ad))
    np.testing.assert_allclose(
        np.asarray(grad_ad), np.asarray(grad_fd), rtol=1e-5, atol=1e-6
    )

    # Batch over trajectories with vmap.
    batch_inc = jax.random.normal(
        jax.random.PRNGKey(99), (4, 32), dtype=jnp.float64
    ) * math.sqrt(dt)
    batched = jax.vmap(
        lambda inc_i: (
            simulate_volterra_fsde(
                ts=ts_short,
                dt=dt,
                order=0.75,
                damping=0.5,
                forcing_scale=0.3,
                increments=inc_i,
            ).latent_state
        )
    )(batch_inc)
    assert batched.shape == (4, 33)


def test_resolvent_reference_and_soe_lalpha_convergence(enable_x64) -> None:
    jnp = pytest.importorskip("jax.numpy")

    for beta in (0.35, 0.65, 0.78, 0.95):
        for t_val, lam in ((0.05, 0.5), (0.5, 0.5), (5.0, 1.2), (20.0, 1.5)):
            ref = _mp_resolvent(t_val, beta, lam)
            got = float(
                resolvent_kernel_reference(
                    jnp.asarray([t_val], dtype=jnp.float64), order=beta, damping=lam
                )[0]
            )
            assert abs(got - ref) / abs(ref) < 1e-10

    # Integer order=1 and zero-damping exact special branches.
    ts_p = jnp.asarray([0.2, 1.5, 4.0], dtype=jnp.float64)
    np.testing.assert_allclose(
        np.asarray(resolvent_kernel_reference(ts_p, order=1.0, damping=0.7)),
        np.exp(-0.7 * np.asarray([0.2, 1.5, 4.0])),
        rtol=1e-14,
    )
    np.testing.assert_allclose(
        np.asarray(resolvent_kernel_reference(ts_p, order=0.6, damping=0.0)),
        np.asarray([0.2, 1.5, 4.0]) ** (-0.4) / math.gamma(0.6),
        rtol=1e-13,
    )

    exact_1 = fit_soe_resolvent(1.0, 0.6, n_modes=16)
    assert exact_1.n_modes == 1
    rep_1 = soe_resolvent_lalpha_error(exact_1, horizon=4.0, tail_index=1.6)
    assert rep_1.lalpha_error < 1e-14

    # Refine cutoffs and mode counts: both L^1 and L^alpha errors decrease cleanly.
    r_coarse = fit_soe_resolvent(0.75, 0.45, n_modes=12, q_min=1e-2, q_max=1e2)
    r_mid = fit_soe_resolvent(0.75, 0.45, n_modes=32, q_min=1e-4, q_max=1e4)
    r_fine = fit_soe_resolvent(0.75, 0.45, n_modes=64, q_min=1e-5, q_max=1e5)

    for alpha in (1.6, 2.0):
        rep_c = soe_resolvent_lalpha_error(
            r_coarse, horizon=5.0, tail_index=alpha, dt=0.05
        )
        rep_m = soe_resolvent_lalpha_error(
            r_mid, horizon=5.0, tail_index=alpha, dt=0.025
        )
        rep_f = soe_resolvent_lalpha_error(
            r_fine, horizon=5.0, tail_index=alpha, dt=0.01
        )
        assert rep_f.l1_error < rep_m.l1_error < rep_c.l1_error
        assert rep_f.lalpha_error < rep_m.lalpha_error < rep_c.lalpha_error
        assert rep_f.discrete_cell_lalpha_error is not None
        assert rep_c.discrete_cell_lalpha_error is not None
        assert rep_f.discrete_cell_lalpha_error < rep_c.discrete_cell_lalpha_error
        if rep_f.relative_lalpha_error < 1.0:
            assert math.isclose(
                rep_f.log_ratio_bound,
                -math.log(1.0 - rep_f.relative_lalpha_error),
                rel_tol=1e-12,
            )


def test_soe_resolvent_fsde_variance_coupling_and_gradients(enable_x64) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    order = 0.78
    damping = 0.4
    sigma = 0.7
    horizon = 2.5
    dt = 0.025
    n_steps = int(round(horizon / dt))
    ts = jnp.arange(n_steps + 1, dtype=jnp.float64) * dt
    resolvent = fit_soe_resolvent(order, damping, n_modes=48, q_min=1e-4, q_max=1e4)

    # Analytic L^2 Gaussian variance: sigma^2 * int_0^T g(u)^2 du.
    rep = soe_resolvent_lalpha_error(resolvent, horizon=horizon, tail_index=2.0)
    analytic_var = (sigma**2) * (rep.lalpha_norm**2)

    keys = jax.random.split(jax.random.PRNGKey(2026), 1024)
    ensemble = jax.vmap(
        lambda k: simulate_soe_resolvent_fsde(
            ts=ts,
            dt=dt,
            resolvent=resolvent,
            forcing_scale=sigma,
            initial_state=0.0,
            innovation=InnovationSpec("gaussian"),
            rng_key=k,
        ).latent_state[-1]
    )(keys)
    mc_var = float(jnp.var(ensemble))
    assert abs(mc_var - analytic_var) / analytic_var < 0.08

    # Coupled shared-driver comparison between O(N^2) Volterra reference and O(NK) SOE:
    # RMS discrepancy improves under step refinement (individual Levy jump steps keep an
    # O(h^(beta-1)) 1 vs 1/Gamma(1+beta) single-step factor between GL and cell-SOE).
    rms_by_dt = []
    for sub_dt in (0.025, 0.005):
        sub_n = int(round(horizon / sub_dt))
        sub_ts = jnp.arange(sub_n + 1, dtype=jnp.float64) * sub_dt
        inc = InnovationSpec("alpha_stable", tail_index=1.6).sample_increments(
            jax.random.PRNGKey(33), (sub_n,), sub_dt, dtype=jnp.float64
        )
        volterra_ref = simulate_volterra_fsde(
            ts=sub_ts,
            dt=sub_dt,
            order=order,
            damping=damping,
            forcing_scale=sigma,
            initial_state=0.5,
            innovation=InnovationSpec("alpha_stable", tail_index=1.6),
            increments=inc,
        )
        soe_approx = simulate_soe_resolvent_fsde(
            ts=sub_ts,
            dt=sub_dt,
            resolvent=resolvent,
            forcing_scale=sigma,
            initial_state=0.5,
            innovation=InnovationSpec("alpha_stable", tail_index=1.6),
            increments=inc,
        )
        rms_rel = float(
            jnp.sqrt(
                jnp.mean((volterra_ref.latent_state - soe_approx.latent_state) ** 2)
            )
            / jnp.maximum(1.0, jnp.sqrt(jnp.mean(volterra_ref.latent_state**2)))
        )
        rms_by_dt.append(rms_rel)
    assert rms_by_dt[0] < 0.035
    assert rms_by_dt[1] < rms_by_dt[0]

    coarse_inc = InnovationSpec("alpha_stable", tail_index=1.6).sample_increments(
        jax.random.PRNGKey(33), (n_steps,), dt, dtype=jnp.float64
    )

    # Autodiff wrt forcing schedule intercept & initial state.
    @jax.jit
    def soe_loss(s0: jax.Array, u0: jax.Array) -> jax.Array:
        out = simulate_soe_resolvent_fsde(
            ts=ts,
            dt=dt,
            resolvent=resolvent,
            forcing_scale=SmoothBasisSchedule(
                intercept=s0, coeffs=(0.2,), basis="cosine"
            ),
            initial_state=u0,
            innovation=InnovationSpec("alpha_stable", tail_index=1.6),
            increments=coarse_inc,
        )
        return jnp.mean(jnp.tanh(out.latent_state) ** 2)

    g_ad = jax.grad(soe_loss, argnums=(0, 1))(
        jnp.asarray(-0.35, dtype=jnp.float64), jnp.asarray(0.4, dtype=jnp.float64)
    )
    assert all(bool(jnp.isfinite(g)) for g in g_ad)


def test_two_stage_synaptic_filter_and_affine_observation_map(enable_x64) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    dt = 0.05
    tau_e = 0.15
    gain = 2.4
    ts = jnp.arange(61, dtype=jnp.float64) * dt
    unit_step = jnp.ones_like(ts)

    filt = TwoStageSynapticFilter(tau_e=tau_e, gain=gain)
    got = filt(unit_step, dt=dt)
    # Continuous step response of (1 + tau_e d/dt)^2 y = gain * 1 starting at 0:
    exact = gain * (1.0 - (1.0 + ts / tau_e) * jnp.exp(-ts / tau_e))
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(exact), atol=1e-14, rtol=1e-14
    )

    obs_map = AffineObservationMap(
        drift=0.25,
        gain=SmoothBasisSchedule(intercept=0.0, coeffs=(0.1,), basis="cosine"),
        synaptic_filter=filt,
    )
    det_res = obs_map.observe(unit_step, dt=dt, ts=ts, mode="deterministic")
    prob_res = obs_map.observe(
        unit_step,
        dt=dt,
        ts=ts,
        mode="probabilistic",
        noise_scale=0.05,
        rng_key=jax.random.PRNGKey(7),
    )
    assert det_res.disclaimer == hp.brain.NON_CLINICAL_DISCLAIMER
    assert prob_res.signals.shape == ts.shape
    assert float(jnp.max(jnp.abs(det_res.signals - prob_res.clean_signals))) == 0.0

    # Autodiff w.r.t. tau_e and filter gain.
    def obs_loss(p: jax.Array) -> jax.Array:
        f = TwoStageSynapticFilter(tau_e=p[0], gain=p[1])
        return jnp.sum(f(unit_step, dt=dt) ** 2)

    p0 = jnp.asarray([0.15, 2.0], dtype=jnp.float64)
    g_obs = jax.grad(obs_loss)(p0)
    eps = 1e-6
    g_fd = np.array(
        [
            float(
                (
                    obs_loss(p0 + jnp.array([eps, 0.0]))
                    - obs_loss(p0 - jnp.array([eps, 0.0]))
                )
                / (2 * eps)
            ),
            float(
                (
                    obs_loss(p0 + jnp.array([0.0, eps]))
                    - obs_loss(p0 - jnp.array([0.0, eps]))
                )
                / (2 * eps)
            ),
        ]
    )
    np.testing.assert_allclose(np.asarray(g_obs), g_fd, rtol=1e-5, atol=1e-6)


def test_blackjax_adapter_guardrails_and_optional_import(enable_x64) -> None:
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    # Programme v6.0 Section 15 guardrail against uncalibrated infinite-variance MCMC.
    with pytest.raises(ValueError, match="allow_infinite_variance"):
        as_blackjax_logdensity(lambda x: -0.5 * x["theta"] ** 2, tail_index=1.6)

    safe_lp = as_blackjax_logdensity(
        lambda x: jnp.where(x["theta"] > 0.0, -0.5 * x["theta"] ** 2, jnp.nan),
        tail_index=2.0,
    )
    assert float(safe_lp({"theta": jnp.asarray(2.0)})) == pytest.approx(-2.0)
    assert float(safe_lp({"theta": jnp.asarray(-1.0)})) == -math.inf

    opt_in_lp = as_blackjax_logdensity(
        lambda x: -0.5 * x["theta"] ** 2,
        tail_index=1.6,
        allow_infinite_variance=True,
    )
    val, grad = jax.value_and_grad(opt_in_lp)(
        {"theta": jnp.asarray(1.5, dtype=jnp.float64)}
    )
    assert float(val) == pytest.approx(-1.125)
    assert float(grad["theta"]) == pytest.approx(-1.5)

    has_blackjax = importlib.util.find_spec("blackjax") is not None
    if has_blackjax:
        mcmc_res = sample_blackjax_nuts(
            opt_in_lp,
            {"theta": jnp.asarray(0.0, dtype=jnp.float64)},
            rng_key=jax.random.PRNGKey(0),
            num_warmup=40,
            num_samples=40,
            num_chains=2,
        )
        assert mcmc_res.samples["theta"].shape == (2, 40)
    else:
        with pytest.raises(ImportError, match="blackjax"):
            sample_blackjax_nuts(
                opt_in_lp,
                {"theta": jnp.asarray(0.0)},
                rng_key=jax.random.PRNGKey(0),
                num_warmup=10,
                num_samples=10,
                num_chains=1,
            )
