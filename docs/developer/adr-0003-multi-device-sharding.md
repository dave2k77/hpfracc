# ADR 0003: Forward-Compatible Multi-Device Sharding Strategy

Status: Accepted (Design Only; Forward-Compatible)

## Context

HPFRACC targets single-node CPU and single-accelerator execution across the
numerical core (`hp.ops`, `hp.solvers`), differentiable models (`hp.nn`,
`hp.train`), Bayesian inference (`hp.prob`), and experimental network models
(`hp.brain`, `hp.observe`). Several workloads naturally scale beyond one device:

- Wide feature/node operator evaluations (`(time, batch, ..., features)`).
- Batched trajectories and parameter sweeps via `jax.vmap` (`NeuralFSDE`
  ensembles, stochastic FSDE ensembles, `grid_calibrate_scalar`).
- Multi-chain HMC (`(n_chains, n_samples, ...)`) and simulation-based
  calibration (`simulation_based_calibration`).
- High-node-count synthetic connectome sweeps (`FractionalWilsonCowan`).

Historical JAX code relied on `jax.pmap` or deprecated `pjit` APIs with separate
collective wrappers (`psum`/`pmean`). Modern JAX unifies SPMD execution around
`jax.sharding.Mesh`, `jax.sharding.NamedSharding`, `jax.sharding.PartitionSpec`,
`jax.jit` layout/sharding propagation, and `jax.experimental.shard_map` (or
`jax.shard_map` in recent JAX releases) for explicit per-shard kernels.

## Decision

1. **Adopt `jax.sharding` (`Mesh` + `NamedSharding` + `PartitionSpec`) as the
   target multi-device abstraction** when multi-device execution is added
   post-v0.1, rather than building new APIs around legacy `pmap` or `pjit`.
2. **Sharding axis assignments by layer (no mandatory implementation in v0.1):**
   - **Data / chain parallelism (`"batch"`, `"chains"`, `"replications"`):**
     Shard leading ensemble, grid, chain, or SBC replication axes across
     devices. All dynamics, likelihoods, and step evaluations stay embarrassingly
     parallel with zero cross-device communication until final reductions (e.g.,
     split-Rhat or ECDF summary).
   - **Feature / node parallelism (`"features"`):**
     For wide uniform operators (`caputo`, `riemann_liouville`,
     `grunwald_letnikov` with scalar order and trailing `(..., features)`),
     shard along the trailing feature axis so history convolutions operate
     independently per device without inter-device time communication.
   - **Coupled graphs (`"nodes"` / replicated or 2D mesh):**
     Keep small connectomes replicated (`P()`) across `"batch"` shards; for
     extremely large dense connectomes beyond single-device HBM, shard rows/cols
     with explicit `(W @ x)` collective contraction at `precision="highest"`.
   - **Avoid time-axis sharding across devices:**
     Cross-device communication inside Caputo full-history causal scans or L1
     corrector loops adds barrier latency at every step; keep temporal
     parallelism intra-device via FFT convolution (`history="fft"`) or chunked
     checkpointed `jax.lax.associative_scan` (`soe_scan="parallel"`).
3. **Current invariants preserved across all v0.1 modules:**
   - Pure functional transformations and explicit `PRNGKey` threading (no hidden
     global RNG or host mutation inside `jit` paths), compatible with SPMD key
     splitting and per-shard seeding.
   - Leading-time (`(time, ..., state_dim)`) and leading-batch/chain
     (`(n_chains, n_samples, ...)`) tensor conventions aligning directly with
     `PartitionSpec("batch", ...)` or `PartitionSpec(None, "features")`.
   - Explicit `precision="highest"` on matrix/SOE contractions, independent of
     mesh layout.
   - Deferred `jax.sharding` orchestration remains caller-side today: callers may
     place inputs via `jax.device_put(..., NamedSharding(mesh, spec))` over
     pure stateless operator/model functions once multi-device validation is
     scoped.

## Consequences

- **Positive:** Single-device v0.1 complexity stays bounded without requiring
  multi-GPU CI hardware to verify correctness gates.
- **Positive:** Modern `jax.sharding` propagation aligns directly with existing
  `hp.ops`, `hp.solvers`, `hp.nn`, and `hp.prob` tensor layouts.
- **Negative / Caveats:** Cross-device parallel reductions (e.g., sharded `sum`
  or `matmul` over `"features"`) can reorder floating-point summation just as
  single-device XLA reduction emitters do (see Bug Resolution Tracker
  `VAL-007`). Callers using float32 sharding on stiff/cancellation-sensitive
  problems should validate against float64 references and record full device
  mesh topology in `Provenance`.
