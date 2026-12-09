# Cookbook 1: Fractional Operators and Caputo Solvers

This tutorial covers selecting history methods, fractional FDE solvers,
precision modes, and CPU/GPU execution policies across `hp.ops` and
`hp.solvers`.

## 1. Selecting an Operator History Policy

All operators expect arrays shaped `(time, ...)` with `0 < alpha < 1`:

```python
import jax
import jax.numpy as jnp
import hpfracc as hp

dt = 0.01
t = jnp.linspace(0.0, 2.0, 201, dtype=jnp.float32)
x = t[:, None] ** 2  # shape (201, 1)

# 1. Exact full-history reference (default)
dx_full = hp.ops.caputo(x, dt=dt, order=0.5)

# 2. Mathematically equivalent O(n log n) FFT convolution
dx_fft = hp.ops.caputo(x, dt=dt, order=0.5, history="fft")

# 3. Finite-window short-memory approximation
dx_win = hp.ops.caputo(
    x, dt=dt, order=0.5, history="short_memory", window_steps=64
)

# 4. Scaled-tail SOE approximation with automatic pole selection
selection = hp.ops.select_soe_poles(0.5, 201, kernel="l1", tol=1e-3)
dx_soe = hp.ops.caputo(
    x,
    dt=dt,
    order=0.5,
    history="soe",
    soe_fit="scaled_tail",
    soe_poles=selection.selected_poles,
    soe_scan="auto",
)
```

For per-state fractional orders (`shape == state_shape`), pass a 1D or trailing
array to `caputo`, `riemann_liouville`, or `grunwald_letnikov` with `full`,
`fft`, or `short_memory` history (`soe` and `t=` nonuniform grids require scalar
order). Check [Validation Methodology](../validation/methodology.md) and
[SOE History](../validation/soe-history.md) for tolerance bounds.

## 2. Explicit, Implicit, Graded-Mesh, and Adaptive Solvers

Preserve working `float32` precision even when `JAX_ENABLE_X64=1` by typing the
fractional order with `jnp.asarray(order, dtype=ts.dtype)`:

```python
import jax
import jax.numpy as jnp
import hpfracc as hp

def stiff_decay(t, state, params, *, rng_key=None, inputs=None):
    del t, rng_key, inputs
    return params["rate"] * state

ts = jnp.linspace(0.0, 2.0, 101, dtype=jnp.float32)
y0 = jnp.asarray([1.0], dtype=jnp.float32)
params = {"rate": jnp.asarray(-5.0, dtype=jnp.float32)}
order = jnp.asarray(0.7, dtype=jnp.float32)

# Implicit fixed-step PECE with stable interval-moment weights
implicit = hp.solvers.ImplicitPredictorCorrector(
    dt=float(ts[1] - ts[0]),
    order=order,
    weight_evaluation="stable",
    newton_iterations=4,
)
res = hp.solvers.simulate(
    model=stiff_decay,
    ts=ts,
    solver=implicit,
    initial_state=y0,
    params=params,
)
print("converged:", res.solver_info.diagnostics["newton_converged"])
```

For `t^alpha` origin singularities, supply a graded grid (`t = (u**r) * T`) to
`hp.solvers.NonUniformPredictorCorrector`, or use
`hp.solvers.AdaptivePredictorCorrector` and mask outputs using
`res.solver_info.diagnostics["valid_mask"]`.

## 3. CPU vs. GPU Crossover Guidance

Based on [Capability Matrix](../validation/capabilities.md#executable-gates-versus-measurement-audits)
measurements (`float32` JIT median on Ryzen AI 7 350 vs. RTX 5070):

- **Use CPU** for single trajectories (`D=1`, `n <= 257`), sequential SOE scans,
  and small scalar ODE inference loops where kernel launch overhead dominates.
- **Use GPU** for wide FFT batches (`caputo_fft`, `50.8x` speedup at `8192x256`),
  parallel SOE scans (`soe_scan="parallel"`, `8.3x` at `8192x256`), and
  batched `jax.vmap` solvers (`64.1x` per-trajectory speedup at batch size `64`).

Run the local scaling and numerical validation suites:

```bash
uv run --frozen python -m benchmarks.numerical.validation_summary --check
uv run --frozen python -m benchmarks.scaling.suite --check
```
