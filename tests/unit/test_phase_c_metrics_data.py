"""Unit tests for Phase C Increment C2 (hp.metrics, hp.data, criticality)."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import hpfracc as hp  # noqa: E402 -- optional backend guard
from benchmarks.criticality.regime_control import (  # noqa: E402
    generate_rows as generate_criticality_rows,
)


def test_trajectory_and_uncertainty_summary_metrics(enable_x64) -> None:
    t = jnp.linspace(0.0, 2.0, 21, dtype=jnp.float32)
    sig = jnp.stack([jnp.sin(t), jnp.cos(t)], axis=-1)
    tsum = hp.metrics.trajectory_summary(sig, dt=0.1)
    assert tsum.mean.dtype == jnp.float32
    assert tsum.n_time == 21 and tsum.dt == 0.1
    np.testing.assert_allclose(tsum.rms, jnp.sqrt(jnp.mean(sig**2, axis=0)), rtol=1e-6)
    np.testing.assert_allclose(tsum.energy, jnp.sum(sig**2, axis=0) * 0.1, rtol=1e-6)
    assert "not biological, clinical" in tsum.disclaimer.lower()
    json.dumps(tsum.to_dict(), allow_nan=False)

    obs = jnp.array([0.0, 1.5, -1.5, 3.0], dtype=jnp.float32)
    mean = jnp.zeros(4, dtype=jnp.float32)
    lower = jnp.full(4, -2.0, dtype=jnp.float32)
    upper = jnp.full(4, 2.0, dtype=jnp.float32)
    unc = hp.metrics.uncertainty_summary(mean, lower, upper, obs, nominal_coverage=0.8)
    assert unc.empirical_coverage == pytest.approx(0.75)
    assert unc.calibration_error == pytest.approx(-0.05)
    assert unc.mean_interval_width == pytest.approx(4.0)
    # One outside point by 1.0 => penalty (2/0.2)*1.0 = 10.0 => mean 4 + 2.5 = 6.5
    assert unc.winkler_score == pytest.approx(6.5, rel=1e-5)
    json.dumps(unc.to_dict(), allow_nan=False)


def test_psd_parseval_and_fractional_spectral_slope_order(enable_x64) -> None:
    rng_key = jax.random.PRNGKey(10)
    white = jax.random.normal(rng_key, (2048, 3), dtype=jnp.float32)
    dt = 0.02
    psd_box = hp.metrics.power_spectral_density(
        white, dt=dt, n_per_seg=256, overlap=0.0, window="boxcar"
    )
    assert psd_box.psd.dtype == jnp.float32
    df = float(psd_box.frequencies[1] - psd_box.frequencies[0])
    # Parseval check: integrated one-sided PSD tracks segment detrended variance
    psd_var = np.asarray(jnp.sum(psd_box.psd, axis=0) * df, dtype=np.float64)
    sample_var = np.asarray(jnp.var(white, axis=0), dtype=np.float64)
    np.testing.assert_allclose(psd_var, sample_var, rtol=0.1)

    slope_white = hp.metrics.psd_slope(white, dt=dt, fmin=0.5, fmax=15.0)
    assert slope_white.valid and slope_white.point is not None
    assert abs(slope_white.point) < 0.25

    brown = jnp.cumsum(white, axis=0)
    slope_brown = hp.metrics.psd_slope(brown, dt=dt, fmin=0.5, fmax=15.0)
    assert slope_brown.valid and slope_brown.point is not None
    assert -2.35 < slope_brown.point < -1.65
    assert (
        abs(slope_brown.diagnostics["aperiodic_exponent"] - (-slope_brown.point))
        < 1e-12
    )

    # Fractional additive noise D_C^alpha y = xi => P(f) ~ f^(-2*alpha)
    ts = jnp.arange(1024, dtype=jnp.float32) * dt

    def _zero_drift(t, y, p, *, rng_key=None, inputs=None):
        del t, p, rng_key, inputs
        return jnp.zeros_like(y)

    def _unit_diff(t, y, p, *, rng_key=None, inputs=None):
        del t, p, rng_key, inputs
        return jnp.ones_like(y)

    slopes = []
    for idx, alpha in enumerate((0.6, 0.75, 0.9)):
        solver = hp.solvers.PredictorCorrector(
            dt=dt, order=jnp.asarray(alpha, dtype=jnp.float32)
        )
        ens = hp.prob.simulate_stochastic_ensemble(
            model=_zero_drift,
            diffusion=_unit_diff,
            ts=ts,
            solver=solver,
            initial_state=jnp.zeros((1,), dtype=jnp.float32),
            params={},
            rng_key=jax.random.PRNGKey(20 + idx),
            n_trajectories=4,
        ).latent_state[:, :, 0]
        est = hp.metrics.psd_slope(ens, dt=dt, fmin=0.5, fmax=15.0)
        assert est.valid and est.point is not None
        assert abs(est.point - (-2.0 * alpha)) < 0.45
        slopes.append(est.point)
    assert slopes[0] > slopes[1] > slopes[2]


def test_dfa_branching_avalanche_and_failure_modes(enable_x64) -> None:
    white = jax.random.normal(jax.random.PRNGKey(3), (1024, 4), dtype=jnp.float32)
    brown = jnp.cumsum(white, axis=0)
    dfa_w = hp.metrics.dfa_exponent(white)
    dfa_b = hp.metrics.dfa_exponent(brown)
    assert dfa_w.valid and dfa_w.point is not None
    assert dfa_b.valid and dfa_b.point is not None
    assert 0.35 < dfa_w.point < 0.65
    assert 1.25 < dfa_b.point < 1.75
    assert dfa_b.point > dfa_w.point + 0.6

    # Branching ratio recovery on Poisson Galton-Watson processes with small immigration
    rng = np.random.default_rng(7)
    recovered_b = []
    for m in (0.6, 0.95, 1.05):
        steps = 1200 if m < 1.0 else 120
        counts = np.zeros(steps, dtype=np.float64)
        counts[0] = 5.0
        for t in range(1, steps):
            lam = min(m * counts[t - 1] + 2.0, 1e8)
            counts[t] = float(rng.poisson(lam))
        b_est = hp.metrics.branching_ratio(counts, mode="ols")
        assert b_est.valid and b_est.point is not None
        assert b_est.lower is not None and b_est.upper is not None
        assert b_est.lower <= b_est.point <= b_est.upper
        recovered_b.append(b_est.point)
    assert recovered_b[0] < recovered_b[1] < recovered_b[2]
    assert abs(recovered_b[0] - 0.6) < 0.12
    assert abs(recovered_b[1] - 0.95) < 0.12

    # Valid multi-channel avalanches
    av_sig = jax.random.normal(jax.random.PRNGKey(12), (1600, 6), dtype=jnp.float32)
    av_est = hp.metrics.avalanche_metrics(
        av_sig, threshold_sd=1.4, min_avalanches=10, rng_key=jax.random.PRNGKey(1)
    )
    assert av_est.valid and av_est.point is not None
    assert av_est.interval_method == "bootstrap"
    assert av_est.lower <= av_est.point <= av_est.upper
    assert av_est.diagnostics["n_avalanches"] >= 10

    # Honest failure reporting on degenerate / short / sparse cascades
    const_sig = jnp.ones((64, 3), dtype=jnp.float32)
    rep_const = hp.metrics.criticality.report(const_sig, dt=0.05)
    for name in ("psd_slope", "dfa", "avalanche", "branching_ratio"):
        assert rep_const.estimates[name].valid is False
        assert rep_const.point_estimates[name] is None
    assert rep_const.warnings

    short_sig = jax.random.normal(jax.random.PRNGKey(4), (8, 2), dtype=jnp.float32)
    assert hp.metrics.dfa_exponent(short_sig).valid is False
    sparse_av = hp.metrics.avalanche_metrics(av_sig, threshold_sd=6.0, min_avalanches=5)
    assert sparse_av.valid is False and sparse_av.point is None


def test_criticality_report_inputs_determinism_and_synthetic_data_roundtrip(
    tmp_path, enable_x64
) -> None:
    conn = hp.brain.random_modular(8, n_modules=2, rng_key=jax.random.PRNGKey(0))
    node = hp.brain.FractionalWilsonCowan(connectivity=conn)
    lead = hp.observe.LinearLeadField.synthetic(4, 8, rng_key=jax.random.PRNGKey(1))

    def _diff(t, s, p, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return jnp.full_like(s, p.get("sigma", 0.03))

    phantom = hp.brain.PhantomBrain(
        connectome=conn, node_model=node, observation=lead, diffusion=_diff
    )
    ts = jnp.linspace(0.0, 8.0, 161, dtype=jnp.float32)
    solver = hp.solvers.PredictorCorrector(
        dt=0.05, order=jnp.asarray(0.8, dtype=jnp.float32)
    )

    dataset = hp.data.generate_synthetic_eeg(
        phantom,
        ts=ts,
        solver=solver,
        regimes=hp.data.default_regime_specs(),
        trials_per_regime=2,
        rng_key=jax.random.PRNGKey(9),
        stochastic=True,
        observation_noise_scale=0.02,
    )
    assert dataset.signals.shape == (6, 161, 4)
    assert dataset.signals.dtype == jnp.float32
    assert dataset.clean_signals.dtype == jnp.float32
    assert dataset.latent_states.shape == (6, 161, 8, 2)
    assert dataset.latent_states.dtype == jnp.float32
    assert "not biological, clinical" in dataset.disclaimer.lower()

    ds_path = tmp_path / "synthetic_eeg.npz"
    hp.data.save_synthetic_dataset(ds_path, dataset)
    with np.load(ds_path, allow_pickle=False) as raw_npz:
        assert "__hpfracc_dataset_manifest__" in raw_npz
    reloaded = hp.data.load_synthetic_dataset(ds_path)
    assert reloaded.signals.dtype == jnp.float32
    assert reloaded.regime_labels == dataset.regime_labels
    np.testing.assert_allclose(reloaded.signals, dataset.signals)
    json.dumps(reloaded.to_dict(), allow_nan=False)

    # Accepts PhantomSimulationResult, ObservationResult, and raw array identically
    ph_res = phantom.simulate(
        ts=ts,
        solver=solver,
        params={"g": 0.45, "p_ext": 0.3, "c_ei": 12.0},
        rng_key=jax.random.PRNGKey(2),
        stochastic=True,
        observation_mode="probabilistic",
        observation_noise_scale=0.02,
    )
    assert ph_res.observation is not None
    rep_ph = hp.metrics.criticality.report(ph_res)
    rep_obs = hp.metrics.criticality.report(ph_res.observation)
    rep_raw = hp.metrics.criticality.report(
        ph_res.observation.signals, dt=float(ts[1] - ts[0])
    )
    for k in rep_ph.metrics:
        assert rep_ph.point_estimates[k] == rep_obs.point_estimates[k]
        assert rep_ph.point_estimates[k] == rep_raw.point_estimates[k]
        assert rep_ph.interval_estimates[k] == rep_obs.interval_estimates[k]

    # Deterministic vs bootstrap reports
    rep_boot1 = hp.metrics.criticality.report(
        ph_res.observation, rng_key=jax.random.PRNGKey(5), n_bootstrap=100
    )
    rep_boot2 = hp.metrics.criticality.report(
        ph_res.observation, rng_key=jax.random.PRNGKey(5), n_bootstrap=100
    )
    assert rep_boot1.interval_estimates == rep_boot2.interval_estimates
    assert "not biological, clinical" in rep_boot1.disclaimer.lower()
    json.dumps(rep_boot1.to_dict(), allow_nan=False)

    # Criticality benchmark suite rows all pass
    rows = generate_criticality_rows()
    assert rows and all(row.passed for row in rows), rows


def test_phase_c2_lazy_jax_import_subprocess() -> None:
    code = """
import sys

class BlockJax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("Blocked eager jax import: " + fullname)

sys.meta_path.insert(0, BlockJax())
import hpfracc as hp

spec = hp.data.RegimeSpec(name="sub", params={"g": 0.2})
est = hp.metrics.MetricEstimate("dfa", 0.5, 0.4, 0.6, 0.95, "normal_se", True)
assert callable(hp.metrics.criticality.report)
assert callable(hp.metrics.power_spectral_density)
assert callable(hp.data.generate_synthetic_eeg)
assert spec.name == "sub" and est.to_dict()["valid"] is True
assert "jax" not in sys.modules
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
