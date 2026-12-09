"""Physics-informed Caputo ansatz recovery with ansatz_pinn_loss and Trainer."""

from __future__ import annotations

import jax.numpy as jnp

import hpfracc as hp


def linear_dynamics(
    t: jnp.ndarray,
    state: jnp.ndarray,
    params: dict[str, jnp.ndarray],
    *,
    rng_key: jnp.ndarray | None = None,
    inputs: jnp.ndarray | None = None,
) -> jnp.ndarray:
    del t, params, rng_key, inputs
    return -0.8 * state


def _safe_pow(base: jnp.ndarray, exp: float) -> jnp.ndarray:
    safe_base = jnp.where(base > 0, base, jnp.asarray(1.0, dtype=base.dtype))
    return jnp.where(base > 0, safe_base**exp, jnp.asarray(0.0, dtype=base.dtype))


def main() -> None:
    alpha = 0.7
    ts = jnp.linspace(0.0, 1.0, 33, dtype=jnp.float32)
    dt = float(ts[1] - ts[0])

    def ansatz(t_grid: jnp.ndarray, params: dict[str, jnp.ndarray]) -> jnp.ndarray:
        c0, c1, c2, c3, c4 = params["c"]
        return (
            c0
            + c1 * _safe_pow(t_grid, alpha)
            + c2 * _safe_pow(t_grid, 2.0 * alpha)
            + c3 * _safe_pow(t_grid, 3.0 * alpha)
            + c4 * _safe_pow(t_grid, 4.0 * alpha)
        )[:, None]

    def loss_fn(params: dict[str, jnp.ndarray]) -> jnp.ndarray:
        return hp.nn.ansatz_pinn_loss(
            ansatz,
            ts,
            linear_dynamics,
            params,
            order=alpha,
            dt=dt,
            initial_condition=jnp.array([1.0], dtype=jnp.float32),
            ic_weight=5.0,
        )

    trainer = hp.train.Trainer(loss_fn, hp.train.adam(0.05), jit=True)
    result = trainer.fit(
        {"c": jnp.zeros(5, dtype=jnp.float32)},
        n_steps=300,
    )
    print(
        {
            "coeffs": [float(v) for v in result.params["c"]],
            "final_loss": float(result.loss_history[-1]),
        }
    )


if __name__ == "__main__":
    main()
