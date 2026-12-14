import jax
import jax.numpy as jnp
from scipy.special import gamma as sp_gamma

import hpfracc as hp


def scalar_decay(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return params["lam"] * state


alpha, T, lam, N = 0.5, 1.0, -1.0, 64
y0 = jnp.asarray([1.0], dtype=jnp.float32)
params = {"lam": jnp.asarray(lam, dtype=jnp.float32)}
a_f32 = jnp.asarray(alpha, dtype=jnp.float32)

u = jnp.linspace(0.0, 1.0, N + 1, dtype=jnp.float32)
ts_uni = u * T
ts_grad = (u ** 2.5) * T

res_uni = hp.solvers.simulate(
    model=scalar_decay,
    ts=ts_uni,
    solver=hp.solvers.PredictorCorrector(
        dt=T / N, order=a_f32, weight_evaluation="stable"
    ),
    initial_state=y0,
    params=params,
)
res_grad = hp.solvers.simulate(
    model=scalar_decay,
    ts=ts_grad,
    solver=hp.solvers.NonUniformPredictorCorrector(order=a_f32),
    initial_state=y0,
    params=params,
)

exact_T = float(sum((lam ** k) / sp_gamma(alpha * k + 1.0) for k in range(40)))
err_uni = abs(float(res_uni.latent_state[-1, 0]) - exact_T)
err_grad = abs(float(res_grad.latent_state[-1, 0]) - exact_T)
print(f"Exact={exact_T:.6f} | uniform_err={err_uni:.3e} | graded={err_grad:.3e}")

adaptive = hp.solvers.AdaptivePredictorCorrector(
    order=a_f32, rtol=1e-4, atol=1e-6, max_steps=512
)


@jax.jit
def solve_adaptive_endpoint(p):
    out = hp.solvers.simulate(
        model=scalar_decay,
        ts=jnp.asarray([0.0, T], dtype=jnp.float32),
        solver=adaptive,
        initial_state=y0,
        params=p,
    )
    mask = out.solver_info.diagnostics["valid_mask"]
    last_idx = jnp.sum(mask.astype(jnp.int32)) - 1
    ok = out.solver_info.diagnostics["success"]
    return out.latent_state[last_idx, 0], last_idx + 1, ok


val, n_valid, ok = solve_adaptive_endpoint(params)
print(
    f"Adaptive JIT={float(val):.6f}, nodes={int(n_valid)}, success={bool(ok)}"
)
