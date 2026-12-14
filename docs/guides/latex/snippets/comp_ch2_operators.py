import jax
import jax.numpy as jnp

import hpfracc as hp

n, T, alpha = 257, 2.0, 0.65
dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
ts = jnp.linspace(0.0, T, n, dtype=dtype)
dt = float(ts[1] - ts[0])
x = (ts ** 2.5)[:, None]

ref = hp.ops.caputo_power_law(ts[1:], power=2.5, order=alpha)[:, None]
dx_full = hp.ops.caputo(x, dt=dt, order=alpha, history="full")
dx_fft = hp.ops.caputo(x, dt=dt, order=alpha, history="fft")
dx_win = hp.ops.caputo(
    x, dt=dt, order=alpha, history="short_memory", window_steps=64
)

sel = hp.ops.select_soe_poles(alpha, n, kernel="l1", tol=1e-3, dtype=dtype)
dx_soe = hp.ops.caputo(
    x,
    dt=dt,
    order=alpha,
    history="soe",
    soe_fit="scaled_tail",
    soe_poles=sel.selected_poles,
    soe_scan="auto",
)

for name, pred in (
    ("full", dx_full),
    ("fft", dx_fft),
    ("short_memory", dx_win),
    ("soe_scaled_tail", dx_soe),
):
    err = float(jnp.max(jnp.abs(pred[1:] - ref)))
    print(f"{name:16s} | max |pred - ref| (t>0) = {err:.3e}")

print("FFT vs full max diff:", float(jnp.max(jnp.abs(dx_fft - dx_full))))
print(
    f"SOE poles={sel.selected_poles}, converged={sel.converged}, "
    f"max_abs_err={sel.selected_max_abs_error:.3e}"
)


def scalar_fft_norm(order_val):
    out = hp.ops.caputo(x, dt=dt, order=order_val, history="fft")
    return jnp.sum(out ** 2)


a0 = jnp.asarray(alpha, dtype=dtype)
ad_grad = float(jax.grad(scalar_fft_norm)(a0))
eps = 1e-4 if dtype == jnp.float32 else 1e-6
fd_grad = float(
    (scalar_fft_norm(a0 + eps) - scalar_fft_norm(a0 - eps)) / (2.0 * eps)
)
rel = abs(ad_grad - fd_grad) / abs(fd_grad)
print(f"d/d(alpha) AD={ad_grad:.6f}, FD={fd_grad:.6f}, rel={rel:.3e}")
