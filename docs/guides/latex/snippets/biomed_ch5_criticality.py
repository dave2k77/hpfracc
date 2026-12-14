import jax
import jax.numpy as jnp

import hpfracc as hp

k_conn, k_lead, k_data, k_rep = jax.random.split(jax.random.PRNGKey(2026), 4)
connectome = hp.brain.random_modular(
    12, n_modules=3, p_intra=0.65, p_inter=0.10, rng_key=k_conn
)
node_model = hp.brain.FractionalWilsonCowan(connectivity=connectome)
lead_field = hp.observe.LinearLeadField.synthetic(
    6, 12, rng_key=k_lead, zero_mean_reference=True
)


def additive_diffusion(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return jnp.full_like(state, params.get("sigma", 0.03))


phantom = hp.brain.PhantomBrain(
    connectome=connectome,
    node_model=node_model,
    observation=lead_field,
    diffusion=additive_diffusion,
)

ts = jnp.linspace(0.0, 20.0, 401, dtype=jnp.float32)
dt = float(ts[1] - ts[0])
solver = hp.solvers.PredictorCorrector(
    dt=dt, order=jnp.asarray(0.8, dtype=ts.dtype)
)

dataset = hp.data.generate_synthetic_eeg(
    phantom,
    ts=ts,
    solver=solver,
    regimes=hp.data.default_regime_specs(),
    trials_per_regime=1,
    rng_key=k_data,
    stochastic=True,
    observation_noise_scale=0.02,
)
hp.data.save_synthetic_dataset("/tmp/hpfracc_ch5_dataset.npz", dataset)
reloaded = hp.data.load_synthetic_dataset("/tmp/hpfracc_ch5_dataset.npz")

dfa_points = []
for idx, label in enumerate(reloaded.regime_labels):
    rep = hp.metrics.criticality.report(
        reloaded.signals[idx],
        dt=dt,
        metrics=("psd_slope", "dfa", "avalanche", "branching_ratio"),
        rng_key=jax.random.fold_in(k_rep, idx),
        min_avalanches=5,
    )
    print(f"[{label}]")
    for name, est in rep.estimates.items():
        print(f"  {name:16s} | valid={est.valid} | point={est.point}")
    pt = rep.point_estimates["dfa"]
    dfa_points.append(0.0 if pt is None else pt)

spec = hp.metrics.power_spectral_density(reloaded.signals[1], dt=dt)
hp.viz.plot_spectrum(
    spec.frequencies,
    jnp.mean(spec.psd, axis=1),
    labels=["Mean sensor PSD (near_critical)"],
    title="Synthetic Phantom PSD (Non-Clinical)",
).save("/tmp/hpfracc_ch5_psd.svg")
hp.viz.plot_benchmark(
    list(reloaded.regime_labels),
    dfa_points,
    title="DFA Exponent Across Controlled Synthetic Regimes",
).save("/tmp/hpfracc_ch5_dfa.svg")
