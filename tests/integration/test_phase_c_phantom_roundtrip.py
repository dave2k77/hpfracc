"""Integration round trip: phantom brain -> synthetic EEG -> criticality report."""

from __future__ import annotations

import json

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

import hpfracc as hp  # noqa: E402 -- optional backend guard


def test_phantom_brain_to_synthetic_eeg_to_criticality_roundtrip(
    tmp_path, enable_x64
) -> None:
    conn = hp.brain.random_modular(
        12,
        n_modules=3,
        p_intra=0.7,
        p_inter=0.1,
        rng_key=jax.random.PRNGKey(10),
        target_spectral_radius=1.0,
    )
    node = hp.brain.FractionalWilsonCowan(connectivity=conn)
    lead = hp.observe.LinearLeadField.synthetic(
        6, 12, rng_key=jax.random.PRNGKey(11), zero_mean_reference=True
    )

    def _diff(t, state, params, *, rng_key=None, inputs=None):
        del t, rng_key, inputs
        return jnp.full_like(state, params.get("sigma", 0.02))

    phantom = hp.brain.PhantomBrain(
        connectome=conn, node_model=node, observation=lead, diffusion=_diff
    )
    ts = jnp.linspace(0.0, 15.0, 301, dtype=jnp.float32)
    solver = hp.solvers.PredictorCorrector(
        dt=0.05, order=jnp.asarray(0.8, dtype=jnp.float32)
    )

    dataset = hp.data.generate_synthetic_eeg(
        phantom,
        ts=ts,
        solver=solver,
        regimes=hp.data.default_regime_specs(),
        trials_per_regime=2,
        rng_key=jax.random.PRNGKey(12),
        stochastic=True,
        observation_noise_scale=0.015,
    )
    archive = tmp_path / "phantom_regimes.npz"
    hp.data.save_synthetic_dataset(archive, dataset)
    loaded = hp.data.load_synthetic_dataset(archive)

    assert loaded.signals.shape == (6, 301, 6)
    assert "not biological, clinical" in loaded.disclaimer.lower()

    latent_e_by_regime: dict[str, list[float]] = {}
    eeg_rms_by_regime: dict[str, list[float]] = {}
    branch_by_regime: dict[str, list[float]] = {}
    for idx, label in enumerate(loaded.regime_labels):
        trial_sig = loaded.signals[idx]
        traj_sum = hp.metrics.trajectory_summary(trial_sig, dt=0.05)
        rep = hp.metrics.criticality.report(
            trial_sig,
            dt=0.05,
            metrics=("psd_slope", "dfa", "avalanche", "branching_ratio"),
            rng_key=jax.random.PRNGKey(100 + idx),
            min_avalanches=5,
        )
        assert "not biological, clinical" in rep.disclaimer.lower()
        assert set(rep.point_estimates) == set(rep.interval_estimates)
        assert rep.point_estimates["psd_slope"] is not None
        assert rep.point_estimates["dfa"] is not None
        assert rep.point_estimates["branching_ratio"] is not None
        lo_b, hi_b = rep.interval_estimates["branching_ratio"]
        assert lo_b is not None and hi_b is not None and lo_b <= hi_b

        latent_e_by_regime.setdefault(label, []).append(
            float(jnp.mean(loaded.latent_states[idx, :, :, 0]))
        )
        eeg_rms_by_regime.setdefault(label, []).append(float(jnp.mean(traj_sum.rms)))
        branch_by_regime.setdefault(label, []).append(
            float(rep.point_estimates["branching_ratio"])
        )
        json.dumps(rep.to_dict(), allow_nan=False)

    mean_latent_e = {k: float(np.mean(v)) for k, v in latent_e_by_regime.items()}
    mean_rms = {k: float(np.mean(v)) for k, v in eeg_rms_by_regime.items()}
    mean_branch = {k: float(np.mean(v)) for k, v in branch_by_regime.items()}
    assert (
        mean_latent_e["subcritical"]
        < mean_latent_e["near_critical"]
        < mean_latent_e["supercritical"]
    )
    assert mean_rms["near_critical"] > mean_rms["subcritical"]
    assert mean_branch["subcritical"] < mean_branch["supercritical"]
    assert mean_branch["near_critical"] > 0.85
