"""End-to-end Phase C phantom-brain to synthetic EEG to criticality report demo."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import hpfracc as hp


def linear_noise_diffusion(
    t: jnp.ndarray,
    state: jnp.ndarray,
    params: dict[str, jnp.ndarray],
    *,
    rng_key: jnp.ndarray | None = None,
    inputs: jnp.ndarray | None = None,
) -> jnp.ndarray:
    del t, rng_key, inputs
    return jnp.full_like(state, params.get("sigma", 0.03))


def main() -> None:
    key_conn, key_lead, key_data, key_report = jax.random.split(
        jax.random.PRNGKey(2026), 4
    )
    connectome = hp.brain.random_modular(
        12,
        n_modules=3,
        p_intra=0.65,
        p_inter=0.1,
        rng_key=key_conn,
        target_spectral_radius=1.0,
    )
    node_model = hp.brain.FractionalWilsonCowan(connectivity=connectome)
    lead_field = hp.observe.LinearLeadField.synthetic(
        6,
        12,
        rng_key=key_lead,
        zero_mean_reference=True,
    )
    phantom = hp.brain.PhantomBrain(
        connectome=connectome,
        node_model=node_model,
        observation=lead_field,
        diffusion=linear_noise_diffusion,
    )

    ts = jnp.linspace(0.0, 20.0, 401, dtype=jnp.float32)
    solver = hp.solvers.PredictorCorrector(
        dt=0.05, order=jnp.asarray(0.8, dtype=jnp.float32)
    )
    dataset = hp.data.generate_synthetic_eeg(
        phantom,
        ts=ts,
        solver=solver,
        regimes=hp.data.default_regime_specs(),
        trials_per_regime=1,
        rng_key=key_data,
        stochastic=True,
        observation_noise_scale=0.02,
    )

    print(dataset.disclaimer)
    for idx, label in enumerate(dataset.regime_labels):
        trial_signals = dataset.signals[idx]
        rep = hp.metrics.criticality.report(
            trial_signals,
            dt=0.05,
            metrics=("psd_slope", "dfa", "avalanche", "branching_ratio"),
            rng_key=jax.random.fold_in(key_report, idx),
            min_avalanches=5,
        )
        traj_stats = hp.metrics.trajectory_summary(trial_signals, dt=0.05)
        print(
            {
                "regime": label,
                "rms": [round(float(v), 4) for v in traj_stats.rms[:3]],
                "point_estimates": rep.point_estimates,
                "interval_estimates": rep.interval_estimates,
            }
        )


if __name__ == "__main__":
    main()
