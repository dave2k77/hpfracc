"""Synthetic drift and diffusion recovery with hp.nn.NeuralFSDE and hp.train.Trainer."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import hpfracc as hp


def linear_drift(
    t: jnp.ndarray,
    state: jnp.ndarray,
    params: dict[str, jnp.ndarray],
    *,
    rng_key: jnp.ndarray | None = None,
    inputs: jnp.ndarray | None = None,
) -> jnp.ndarray:
    del t, rng_key, inputs
    return params["rate"] * state


def constant_diffusion(
    t: jnp.ndarray,
    state: jnp.ndarray,
    params: dict[str, jnp.ndarray],
    *,
    rng_key: jnp.ndarray | None = None,
    inputs: jnp.ndarray | None = None,
) -> jnp.ndarray:
    del t, state, rng_key, inputs
    return params["sigma"]


def main() -> None:
    ts = jnp.linspace(0.0, 0.6, 25, dtype=jnp.float32)
    solver = hp.solvers.PredictorCorrector(dt=float(ts[1] - ts[0]), order=0.8)
    model = hp.nn.NeuralFSDE(
        drift=linear_drift, diffusion=constant_diffusion, solver=solver
    )
    y0 = jnp.asarray(1.0, dtype=jnp.float32)
    truth = {
        "rate": jnp.asarray(-0.9, dtype=jnp.float32),
        "sigma": jnp.asarray(0.35, dtype=jnp.float32),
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

    def loss_fn(params: dict[str, jnp.ndarray], step_key: jnp.ndarray) -> jnp.ndarray:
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
        "rate": jnp.asarray(-0.2, dtype=jnp.float32),
        "sigma": jnp.asarray(0.1, dtype=jnp.float32),
    }
    trainer = hp.train.Trainer(loss_fn, hp.train.adam(0.05), jit=True, stochastic=True)
    result = trainer.fit(init_params, n_steps=45, rng_key=jax.random.PRNGKey(3))
    print(
        {
            "rate": float(result.params["rate"]),
            "sigma": float(result.params["sigma"]),
            "final_loss": float(result.loss_history[-1]),
        }
    )


if __name__ == "__main__":
    main()
