import jax.numpy as jnp

import hpfracc as hp


def step_compartment(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return (params["u_inf"] - state) / params["tau"]


ts = jnp.linspace(0.0, 12.0, 241, dtype=jnp.float32)
dt = float(ts[1] - ts[0])
y0 = jnp.asarray([0.0], dtype=jnp.float32)
params = {
    "u_inf": jnp.asarray(1.0, dtype=jnp.float32),
    "tau": jnp.asarray(1.5, dtype=jnp.float32),
}

alphas = (0.55, 0.75, 0.95)
trajectories = []
for alpha in alphas:
    solver = hp.solvers.PredictorCorrector(
        dt=dt,
        order=jnp.asarray(alpha, dtype=ts.dtype),
        weight_evaluation="stable",
    )
    res = hp.solvers.simulate(
        model=step_compartment,
        ts=ts,
        solver=solver,
        initial_state=y0,
        params=params,
    )
    trajectories.append(res.latent_state[:, 0])
    print(
        f"alpha={alpha:.2f} | y(1.0)={float(res.latent_state[20, 0]):.4f} "
        f"| y(12.0)={float(res.latent_state[-1, 0]):.4f}"
    )

stiff_solver = hp.solvers.ImplicitPredictorCorrector(
    dt=dt,
    order=jnp.asarray(0.75, dtype=ts.dtype),
    newton_iterations=4,
    weight_evaluation="stable",
)
stiff_res = hp.solvers.simulate(
    model=step_compartment,
    ts=ts,
    solver=stiff_solver,
    initial_state=y0,
    params={
        "u_inf": jnp.asarray(1.0, dtype=jnp.float32),
        "tau": jnp.asarray(0.125, dtype=jnp.float32),
    },
)
converged = bool(jnp.all(stiff_res.solver_info.diagnostics["newton_converged"]))
print("Implicit Newton converged:", converged)

plot = hp.viz.plot_trajectory(
    ts,
    jnp.stack(trajectories, axis=1),
    labels=[f"alpha={a:.2f}" for a in alphas],
    title="Fractional Step Response Across Memory Orders",
    xlabel="Time (a.u.)",
    ylabel="Compartment State y(t)",
)
plot.save("/tmp/hpfracc_ch3_relaxation.svg")
