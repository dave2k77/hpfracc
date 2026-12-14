import jax
import jax.numpy as jnp

import hpfracc as hp

k_conn, k_lead, k_sim = jax.random.split(jax.random.PRNGKey(42), 3)

connectome = hp.brain.random_modular(
    n_nodes=12,
    n_modules=3,
    p_intra=0.65,
    p_inter=0.10,
    rng_key=k_conn,
    normalize="spectral_radius",
    target_spectral_radius=1.0,
)
node_model = hp.brain.FractionalWilsonCowan(connectivity=connectome)
lead_field = hp.observe.LinearLeadField.synthetic(
    n_channels=6, n_nodes=12, rng_key=k_lead, zero_mean_reference=True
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

probe_state = jnp.broadcast_to(
    jnp.asarray([0.12, 0.10], dtype=jnp.float32), (12, 2)
)
probe_params = {"g": 0.45, "p_ext": 0.3, "c_ei": 12.0}
eigs = jnp.linalg.eigvals(node_model.jacobian(probe_state, params=probe_params))
print(
    f"Spectral radius: {connectome.spectral_radius:.3f} | "
    f"Max Re(lambda): {float(jnp.max(jnp.real(eigs))):.3f}"
)

ts = jnp.linspace(0.0, 20.0, 401, dtype=jnp.float32)
solver = hp.solvers.PredictorCorrector(
    dt=float(ts[1] - ts[0]),
    order=jnp.asarray(0.80, dtype=ts.dtype),
    weight_evaluation="direct",
)
result = phantom.simulate(
    ts=ts,
    solver=solver,
    initial_state=probe_state,
    params={**probe_params, "sigma": 0.03},
    rng_key=k_sim,
    stochastic=True,
    observe=True,
    observation_mode="probabilistic",
    observation_noise_scale=0.02,
)
print("Latent shape:", result.simulation.latent_state.shape)
print("Sensor shape:", result.observation.signals.shape)
print("Disclaimer:", result.disclaimer)

hp.viz.plot_connectome(connectome, title="Synthetic Connectome Proxy").save(
    "/tmp/hpfracc_ch4_connectome.svg"
)
hp.viz.plot_trajectory(
    ts,
    result.observation.signals[:, :3],
    labels=["Ch 0", "Ch 1", "Ch 2"],
    title="Synthetic Linear Lead-Field Sensor Proxy",
).save("/tmp/hpfracc_ch4_sensors.svg")
