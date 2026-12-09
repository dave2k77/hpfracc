"""Graph-coupled FODE recovery using GraphCoupledDynamics and NeuralFODE."""

from __future__ import annotations

import jax.numpy as jnp

import hpfracc as hp


def node_dynamics(
    t: jnp.ndarray,
    state: jnp.ndarray,
    params: dict[str, jnp.ndarray],
    *,
    rng_key: jnp.ndarray | None = None,
    inputs: jnp.ndarray | None = None,
) -> jnp.ndarray:
    del t, rng_key, inputs
    return params["rate"] * state


def main() -> None:
    ts = jnp.linspace(0.0, 0.8, 33, dtype=jnp.float32)
    dt = float(ts[1] - ts[0])
    solver = hp.solvers.PredictorCorrector(dt=dt, order=0.75)
    adjacency = jnp.array(
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]],
        dtype=jnp.float32,
    )
    dynamics = hp.nn.GraphCoupledDynamics(
        local_dynamics=node_dynamics,
        connectivity=adjacency,
        coupling_param="kappa",
        mode="diffusive",
    )
    model = hp.nn.NeuralFODE(dynamics=dynamics, solver=solver)
    y0 = jnp.array([1.5, 0.2, -0.8], dtype=jnp.float32)
    truth = {
        "rate": jnp.asarray(-0.5, dtype=jnp.float32),
        "kappa": jnp.asarray(0.7, dtype=jnp.float32),
    }
    target = model(ts=ts, initial_state=y0, params=truth).latent_state

    def loss_fn(params: dict[str, jnp.ndarray]) -> jnp.ndarray:
        return hp.train.trajectory_loss(
            model, ts=ts, initial_state=y0, params=params, target=target
        )

    init_params = {
        "rate": jnp.asarray(-0.2, dtype=jnp.float32),
        "kappa": jnp.asarray(0.1, dtype=jnp.float32),
    }
    result = hp.train.Trainer(loss_fn, hp.train.adam(0.05), jit=True).fit(
        init_params, n_steps=60
    )
    print(
        {
            "rate": float(result.params["rate"]),
            "kappa": float(result.params["kappa"]),
            "final_loss": float(result.loss_history[-1]),
        }
    )


if __name__ == "__main__":
    main()
