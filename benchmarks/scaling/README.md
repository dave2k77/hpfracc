# Scaling Benchmark Suite

Measures JIT compile latency, steady-state median execution time, host RSS,
Python `tracemalloc` peak bytes, and accelerator device peak memory across:

1. **Sequence-length scaling (`sequence_scaling`)**: `hp.ops.caputo` with
   `history="fft"` and `history="soe"` (`soe_fit="scaled_tail"`,
   `soe_scan="auto"`).
2. **Node-count scaling (`node_scaling`)**: `hp.brain.PhantomBrain` coupled
   Wilson-Cowan + `LinearLeadField` forward simulations across connectome sizes.
3. **Batching efficiency (`batching_efficiency`)**: `jax.vmap`-batched
   `hp.solvers.simulate` across batch sizes, verifying per-trajectory speedup.

Run:

```bash
uv run --frozen python -m benchmarks.scaling.suite --check
uv run --frozen python -m benchmarks.scaling.suite --check --json
```
