# Capability and Evidence Matrix

Status: Current development boundary after numerical checkpoint `e19f0c1` and
the validation/tooling consolidation and conditional prescribed-forcing extension.
Core operator/solver APIs remain provisional except explicitly experimental
extensions; model/probabilistic layers remain experimental.

**Implemented support and numerical evidence are different columns.** A passing
case does not validate every cross-product of grid, order, history, precision,
signal and transformation. The linked tests/audits define the actual cases.

## Operator combinations

All operators take arrays with leading time axis `(time, ...)`, and orders in
`0 < alpha < 1`. Per-state orders broadcast to the trailing state shape, not to
the time axis. RL uses the GL discretization with zero prehistory.

| Operator / grid | History | Order shape | Principal evidence and limits |
| --- | --- | --- | --- |
| Uniform Caputo L1 | `full` | Scalar or per-state | Constants, power laws, selected `2-alpha` convergence, input/order gradients and JIT. Dense reference application. |
| Uniform GL/RL | `full` | Scalar or per-state | Independent RL constants/power laws, first-order convergence, input/order gradients and JIT. Dense reference application. |
| Uniform Caputo/GL/RL | `fft` | Scalar or per-state | Forward equivalence to the reference, selected JIT/input gradients, and dedicated scalar/per-state order-gradient finite differences in explicitly checked float32/float64 execution on CPU/CUDA. Real and complex uniform-grid FFT implementation; selected cases do not establish arbitrary-shape or long-horizon coverage. |
| Uniform Caputo/GL/RL | `short_memory` | Scalar or per-state | Independent truncated sums, discarded-tail bounds, real/complex signals, JIT/outer batching, and Caputo/GL input/per-state-order gradients. Windowed execution; physical history shrinks if `dt` is refined at fixed window. |
| Uniform Caputo/GL/RL | `soe`, `soe_fit="legacy"` | Scalar only | Recursive fitted-sum consistency and selected scalar input/order gradients. Original fitting policy remains default and has documented poor long-sequence/conditioning regimes. |
| Uniform Caputo/GL/RL | `soe`, `soe_fit="scaled_tail"` | Scalar only | Streamed fitting, independent fitted-sum and analytic checks, conditional absolute bounds, `select_soe_poles` / `soe_tol` candidate selection without dense fallback, `soe_scan` (`sequential` + GPU/TPU checkpointed chunked `associative_scan` `parallel` mode with `precision="highest"`), compile-time static-order fit folding, real/complex application and scalar JVP/VJP order gradients. Exact first weight; GL/RL uses a positive-prefix/increment identity. Note: the fixed 400-iteration projected-gradient fitter can show non-monotonic kernel error and hits an accuracy floor around `~1.7e-3` at `alpha=0.3, n=256`. Dense `full` and `fft` follow IEEE-754 `0 * NaN` propagation, unlike `short_memory` / `soe`. |
| Nonuniform/graded Caputo L1, `t=nodes` | `full` only | Scalar only | Uniform-grid consistency, power-law/graded refinement, high-precision interval moments, selected order gradients and JIT. |

Nonuniform GL/RL, nonuniform accelerated/truncated histories, vector SOE orders,
time-varying order fields and orders outside `(0,1)` are not supported by these
contracts. Accepting a broadcastable array is not evidence of a new mathematical
order convention.

Source evidence:

- `tests/unit/test_fractional_operators.py`, `test_convergence_order.py`,
  `test_alpha_gradients.py`, `test_vector_orders.py`;
- `tests/unit/test_fft_history.py`, `test_nonuniform_grids.py`,
  `test_graded_mesh_precision.py`, `test_integer_time_grids.py`;
- `tests/unit/test_fft_order_gradients.py` checks selected scalar/per-state FFT
  order derivatives against finite differences and full-history derivatives;
- The [FFT precision correction](audits/fft-order-gradients-2026-11-10/README.md)
  preserves the initially failing dtype assertions and corrected CPU/CUDA runs;
- [Windowed history](windowed-history.md), [recursive SOE](soe-history.md),
  `tests/unit/test_windowed_history.py`, `test_soe_recursive.py`,
  `tests/unit/test_experimental_and_minor_fixes.py`,
  `tests/unit/test_phase_a_coverage.py` and
  `tests/unit/test_gpu_and_parallel_features.py`.

## Deterministic solver combinations

All current deterministic solvers use scalar order and full history. State paths
convert the initial state to an array; general nested **state** pytrees are not
implemented merely because annotations use `PyTree`. Parameter and input pytrees
are supported where the model and documented input convention support them.

| Configuration | Grid / evaluation | Differentiation and evidence boundary |
| --- | --- | --- |
| `PredictorCorrector` | Uniform, matching positive `dt`; `weight_evaluation="direct"` default or `"stable"` | Selected analytic/refinement, state/parameter/order gradients, trailing shapes and JIT. Stable evaluation changes roundoff, not the PECE method/order. |
| `ImplicitPredictorCorrector` | Uniform, matching `dt`; direct or stable weights; fixed Newton iterations | Selected linear/stiff and nonlinear/coupled references, `E_alpha(-t^alpha)` / smooth cubic convergence, mixed-scale nonlinear decay, state/parameter/order gradients (`jax.grad` vs FD) and residual diagnostics. Coarse steps can lose positivity even with a converged corrector. |
| `NonUniformPredictorCorrector` | Supplied increasing nodes; stable interval moments | Uniform consistency, graded refinement, mixed state-scale invariance, state/parameter/order gradients (`jax.grad` vs FD) and JIT consistency. Explicit PECE remains step-size-limited on stiff rates. |
| `AdaptivePredictorCorrector` | Bounds supplied, mesh selected internally; default step doubling or experimental subdivision | Selected reference problems and frozen-mesh state/parameter/order sensitivities. Controller decisions and mesh topology are not differentiated. Completion is not a global-error guarantee. |
| `AdaptiveForcingQuadrature` with `BoundedForcing` (experimental) | Real float32/float64 bounds/states, adaptive mesh; prescribed C2 forcing and concrete global curvature bound | Conditional full-history nodal interpolation envelope, excluding roundoff/RHS-evaluation error. Independent 60-case audit, nonuniform consistency, tensor states, JIT and frozen-mesh state/parameter/order gradients. No state-feedback or dense-output bound. |

The stable uniform setting is a precision option, not an API stability-tier
promotion. Uniform direct/stable evidence is in [uniform weights](uniform-weights.md);
nonlinear limitations are in [the implicit audit](implicit-nonlinear.md).
The [selected scientific-acceptance policy](scientific-acceptance.md) separately
checks coherent measurements, reported/independent residuals and continuous
errors. Its historical direct float32 weak-decay failures are retained in the
[pre-repair bundle](audits/scientific-acceptance-2026-11-10/README.md). After
NUM-004's cancellation-safe direct-weight repair, all eight
[new report variants](audits/num004-direct-precision-2026-11-10/README.md) pass
the unchanged policy: 32 required-success cases are accepted, and 16 negative
controls remain rejected with passing policy flags. **Legacy direct
floating-point roundoff is not preserved.** The default direct selector,
full-history method, normalization, Newton updates/tolerances and explicit
stable interval-moment path are unchanged; the separate stochastic kernel is
untouched. This is selected-gate evidence, not arbitrary nonlinear/stiff
float32 accuracy. Local full CPU/CUDA suites pass; independent review and remote
multi-version/release gates are separate. Expected
rejections are never counted as accepted trajectories.

The later [NUM-005 accumulation candidate](audits/num005-stable-precision-2026-11-10/README.md)
replaces shared history contraction with an explicit working-dtype weighted
reduction. Its original four regressions and 25 compatibility cases pass on
CPU/CUDA, including private-helper complex semantics and shared solver paths;
this does not establish public complex implicit support. All eight frozen-policy
reports pass without changing their roles or budgets. Full CPU/CUDA suites pass
879 tests each; review and release are separate. Captured reduction-emitter
variation excludes a cross-compilation bitwise guarantee; it is not a broader
stiffness or adaptive-accuracy guarantee.

Adaptive limitations and paired-work evidence are in
[calibration](adaptive-calibration.md), [startup](adaptive-startup.md),
[subdivision](adaptive-subdivision.md), [runtime](adaptive-runtime.md),
[dense runtime](adaptive-runtime-dense.md), and [coupled cases](adaptive-coupled.md).
The restricted curvature-based contract and its assumptions are in
[bounded prescribed forcing](bounded-forcing.md).

Per-state solver orders, compressed solver histories, an adaptive/implicit
combination and dense output remain unimplemented. Adaptive results are padded;
use the accepted-prefix mask. Time-series input interpolation on adaptive meshes
is not supplied automatically.

## Precision, transformations and result containers

| Concern | Current boundary |
| --- | --- |
| Float32 / float64 | Both have case-specific CPU evidence. Float64 requires JAX x64 enabled. Input/order/default-dtype promotion can affect actual execution dtype; inspect returned arrays and record the x64 setting. Legacy SOE fitting uses JAX's default floating dtype. |
| Accelerator execution | JAX-native code targets CPU or a single accelerator (`ENV-002` separate CUDA 13 environment). Every operator, dense history, and SOE contraction specifies `precision="highest"` (`NUM-001`, `NUM-002`, `NUM-006`) to avoid TF32 drift on NVIDIA Ampere/Blackwell (`32x32 @ 32x256` `float32` RTX 5070 error `4.822e-6` vs `7.880e-3` TF32). `gpu` / `tpu` SOE (`n >= 64`) uses checkpointed chunked `lax.associative_scan` by default (`soe_scan="auto"`). Measured RTX 5070 CUDA 13 verification and CPU/GPU crossover timings are recorded below; multi-GPU sharding remains post-v0.1 (`ADR 0003` documents forward-compatible `jax.sharding` design). |
| JIT validation | Shape checks can run while tracing. Value-dependent order/grid checks generally require eager inputs; compiled callers must supply validated values. |
| Whole results | Frozen dataclasses are not registered whole-result JAX pytrees. Return numerical array fields and numeric diagnostics from compiled wrappers. |
| Serialization | Metadata has `to_dict()` exports where values are concrete; trajectory arrays need explicit serialization. Runtime context is captured explicitly with `current_provenance()`. |
| Import behavior | Package import and metadata dataclasses do not load JAX. Numerical calls and explicit runtime-provenance capture request it lazily. |
| Gradients | Evidence is target/path-specific. A differentiable JAX expression or a finite smoke-test gradient is not automatically a validated sensitivity across all configurations. Adaptive derivatives hold the realized mesh fixed. |

## Experimental layers

| Surface | Implemented / validated boundary |
| --- | --- |
| `nn.NeuralFODE`, `nn.NeuralFSDE`, PINN losses, and `nn.GraphCoupledDynamics` | Explicit parameter pytrees, solver-backed FODE/FSDE trajectories (`ensemble`), Caputo residual/PINN losses (`full`/`fft`/`soe`/nonuniform `t=`), and `(n_nodes, n_nodes)` graph coupling (`raw`/`diffusive`/`normalized_laplacian`, `precision="highest"`). Selected analytic, convergence-slope, JIT/FD gradient, `float32` preservation, and synthetic recovery tests pass; adaptive trajectories still require manual `valid_mask` handling. |
| `train.Trainer`, pure-JAX optimizers, callbacks, and checkpoints | JIT/eager optimization with pure-JAX `sgd`/`adam` and Optax-style `(init, update)` duck-typing, deterministic/stochastic `PRNGKey` training, early stopping, NaN recovery/restoration, and pickle-free `.npz` + JSON checkpoints (`Provenance`). |
| `prob.simulate_stochastic` & `prob.simulate_stochastic_ensemble` | Additive-noise fractional simulation on a uniform grid, scalar `1/2 < alpha < 1`, direct weight evaluation only, with `jax.vmap` ensemble batching (`(time, n_trajectories, ...)`). Fixed-key reproducibility, ensemble-vs-single parity, and selected linear mean/variance evidence. Multiplicative/nonlinear stochastic accuracy and broad stochastic sensitivity claims remain outside this evidence. |
| Scalar-grid calibration / prediction | Gaussian likelihood, `jax.vmap` parameter-grid evaluation, normalized scalar-grid posterior weights and weighted predictive summaries. Host-orchestrated wrappers trace per call rather than providing a persistent JIT inference engine. |
| JAX-native VI, HMC, sample PPC & SBC | Mean-field Gaussian VI (`fit_vi`, `sample_vi`), multi-chain HMC with warmup dual averaging and frozen post-warmup step size (`HMCSampler`, `sample_hmc`), `split_rhat` / FFT-Geyer `effective_sample_size` / `flatten_chains`, sample-based predictive checks (`posterior_predictive_samples`, `posterior_predictive_check`), and `simulation_based_calibration`. Tested on closed-form diagonal/correlated Normal-Normal posteriors, `float32` preservation under `enable_x64`, divergence guards, conjugate & FODE SBC, and end-to-end `tests/integration/test_phase_b_roundtrip.py` fit-to-predict round trips. General non-Gaussian/hierarchical geometries and unconstrained parameter transforms remain caller responsibility. |
| `brain.random_modular`, `brain.FractionalWilsonCowan`, `brain.PhantomBrain`, `observe.LinearLeadField`, `observe.run` | Synthetic block-modular connectomes (`spectral_radius`/`row_sum`/`none`), E/I Wilson-Cowan Caputo node dynamics with `precision="highest"`, linear lead-field projection (`deterministic`/`probabilistic`), and `PhantomBrain.simulate`. Model-relative decoupled Mittag-Leffler checks, regime Jacobian shifts, sensitivity (`dt`, `alpha`, params, seeds), JIT/FD gradients, `float32` preservation, and explicit `NON_CLINICAL_DISCLAIMER` + `Provenance` exports are tested; no biological, clinical, or biophysical realism is implied. |
| `metrics.*`, `metrics.criticality.report`, & `data.*` | Trajectory, Welch PSD/slope, uncertainty coverage/Winkler, DFA, discrete Clauset avalanche size exponent, branching ratio (`ols`/`ratio`), point-vs-interval `CriticalityReport`, `default_regime_specs`, `generate_synthetic_eeg`, and pickle-free `.npz` dataset persistence. Tested against Parseval variance, fractional additive-noise `-2*alpha` slopes, white/Brownian DFA, Poisson branching recovery, degenerate-signal `valid=False` guards, `benchmarks.criticality.regime_control --check`, and `tests/integration/test_phase_c_phantom_roundtrip.py`; strictly model- and measurement-relative. |
| `config.ExperimentConfig`, `config.ExperimentManifest`, `config.run_experiment`, & `cli.main` | Canonical JSON config hashing (`config_sha256`), deterministic `fode_recovery` / `probabilistic_vi_hmc` / `phantom_criticality` runners preserving `float32` under `JAX_ENABLE_X64=1`, artifact SHA-256 verification (`verify_manifest`), committed `experiments/` configs/manifests, and non-JAX-eager `python -m hpfracc.cli` (`info`, `run-experiment`, `verify-manifest`, `validate`). Verified in `tests/unit/test_phase_d_infra_viz.py`. |
| Visualization (`viz`) | Pure-Python deterministic SVG helpers (`plot_trajectory`, `plot_spectrum`, `plot_connectome`, `plot_posterior`, `plot_benchmark`) returning `PlotArtifact` with `NON_CLINICAL_DISCLAIMER`, `Provenance`, `.save()`, JSON `to_dict()`, optional duck-typed Matplotlib `ax` hooks, and zero core dependencies or eager JAX loading. Verified in `tests/unit/test_phase_d_infra_viz.py`. |

Evidence: `tests/unit/test_nn_fode.py`, `test_probabilistic_phase5.py`,
`test_phase_b_models.py`, `test_phase_b_train.py`, `test_phase_b_prob.py`,
`tests/unit/test_phase_c_brain_observe.py`,
`tests/unit/test_phase_c_metrics_data.py`,
`tests/unit/test_phase_d_infra_viz.py`,
`tests/integration/test_phase_b_roundtrip.py`,
`tests/integration/test_phase_c_phantom_roundtrip.py`, and the runnable examples in
`examples/fractional_ode/`, `examples/sciml/`, `examples/phantom_brain/`, and `experiments/`. The package remains research
software with the existing domain-model guardrails.

## Executable gates versus measurement audits

After `uv sync --locked --extra dev`, the aggregate command is:

```bash
uv run --frozen python -m benchmarks.numerical.validation_summary --check
uv run --frozen python -m benchmarks.numerical.memory_scaling --check
uv run --frozen python -m benchmarks.numerical.memory_scaling --suite crossover --check
```

`memory_scaling --check` isolates each forward and reverse-mode `(mode, length)`
run across `full`, `fft`, `short_memory`, and `scaled_tail` SOE in subprocess
workers, recording steady-state timings, `ru_maxrss`, `tracemalloc` peak bytes,
XLA compiled `temp_size_in_bytes`, and accelerator `device.memory_stats()`
(`peak_bytes_in_use`, `bytes_limit`). Passing `--suite crossover` measures
CPU-vs-GPU regime boundaries across wide-feature operators, `vmap` solvers, and
probabilistic ensembles. On Linux (`AMD Ryzen AI 7 350` CPU vs. `NVIDIA GeForce
RTX 5070 Laptop GPU`, `float32`):

| Workload (`float32`, JIT median) | CPU (ms) | RTX 5070 (ms) | Speedup | GPU `dev_peak_B` |
| --- | ---: | ---: | ---: | ---: |
| `caputo_fft` (`n=8192, feat=256`) | `17.400` | `0.342` | `50.82x` | `96.00 MiB` |
| `caputo_soe_sequential` (`n=2048, feat=4`) | `0.237` | `10.177` | `0.02x` | `128.04 MiB` |
| `caputo_soe_parallel` (`n=2048, feat=4`) | `0.309` | `0.191` | `1.62x` | `128.04 MiB` |
| `caputo_soe_sequential` (`n=8192, feat=256`) | `4.273` | `40.271` | `0.11x` | `136.01 MiB` |
| `caputo_soe_parallel` (`n=8192, feat=256`) | `23.431` | `2.815` | `8.32x` | `136.01 MiB` |
| `solver_single_d1` (`n=257, D=1`) | `1.156` | `1.701` | `0.68x` | `32.00 MiB` |
| `solver_vmap_b256_d16` (`n=257, B=256, D=16`) | `66.613` | `2.179` | `30.57x` | `20.05 MiB` |
| `prob_simulate_stochastic_ensemble` (`n=65, 256` traj) | `2.747` | `0.874` | `3.14x` | `96.13 MiB` |
| `prob_grid_calibrate_scalar` (host call, `grid=128`) | `263.775` | `332.365` | `0.79x` | `160.13 MiB` |

Practical backend guidance: keep small single-trajectory solvers (`n <= 257, D=1`)
and sequential SOE scans on CPU; use GPU for `fft`/`full` wide batches, batched
`vmap` solvers, stochastic ensembles, and chunked `soe_scan="parallel"`. Note
cuBLAS-backed paths (`full`, `soe`) reserve a ~`128–136 MiB` workspace pool on
CUDA, whereas `fft` and `short_memory` peak under `0.30 MiB` at `2048x4`.

Its **28 fixed rows** comprise eight baseline, twelve core-hardening and eight
history/bounded-forcing extension cases. The new rows check scaled-tail Caputo/RL analytic
behavior, recursive fitted-sum consistency, an order gradient, stable uniform
coefficients, explicit/implicit stable solver behavior, and a prescribed quadratic
forcing bound. Their configurations
and tolerances are recorded in `details`; see [methodology](methodology.md).
They do not cover every table entry above.

The larger audit commands have distinct check semantics. For example, SOE
accuracy audits can pass with poor but finite legacy fits, while an implicit
measurement audit can retain correctly labeled nonfinite trajectories. Read each
audit's definition; a successful process is not a universal accuracy certificate.

Remaining Phase A work includes general state-dependent adaptive error calibration
(`SCI-001`), remote CI verification on the final reviewed revision, and final
clean-source candidate sign-off. The matrix records these open boundaries rather
than treating implemented combinations as universally validated.

### Inference and Scaling Benchmark Suites (`benchmarks.inference` & `benchmarks.scaling`)

Alongside `benchmarks.numerical` and `benchmarks.criticality.regime_control`,
Phase D Increment D2 adds inference and scaling suites (also runnable via
`python -m hpfracc.cli validate --suite all`):

```bash
uv run --frozen python -m benchmarks.inference.suite --check --json
uv run --frozen python -m benchmarks.scaling.suite --check --json
```

Measured `float32` results on Linux (`AMD Ryzen AI 7 350` CPU vs.
`NVIDIA GeForce RTX 5070 Laptop GPU`, JAX `0.10.1`, commit `541d277`):

| Suite / Case (`float32`) | CPU | RTX 5070 CUDA 13 | GPU `dev_peak_B` |
| --- | ---: | ---: | ---: |
| `inference.vi_linear_fode` (`250` steps, `abs_error`) | `0.6286 s` (`err=5.13e-3`) | `0.9883 s` (`err=5.13e-3`) | `80.00 MiB` |
| `inference.hmc_linear_fode` (`2x200`, `ess=400`, `ppc_cov=0.905`) | `3.5232 s` (`113.5 ESS/s`) | `5.5944 s` (`71.5 ESS/s`) | `144.05 MiB` |
| `inference.sbc_conjugate_normal` (`24` reps, `chi2_pvalue`) | `2.0784 s` (`p=0.7006`) | `3.5532 s` (`p=0.5397`) | `144.05 MiB` |
| `scaling.sequence_caputo_fft` (`n=2048, feat=16`, median) | `0.4678 ms` (`compile 45.90 ms`) | `0.0445 ms` (`compile 54.81 ms`) | `32.30 MiB` |
| `scaling.sequence_caputo_soe` (`n=2048, feat=16`, `12` poles) | `0.3606 ms` (`compile 132.11 ms`) | `0.3545 ms` (`compile 1454.17 ms`) | `128.02 MiB` |
| `scaling.node_phantom_brain` (`32` nodes, `65` steps) | `0.2594 ms` (`compile 179.64 ms`) | `0.8131 ms` (`compile 399.25 ms`) | `128.14 MiB` |
| `scaling.batching_vmap_solver` (`b=64, D=8`, per-traj speedup) | `7.19x` (`0.0317 ms/traj`) | `64.14x` (`0.0073 ms/traj`) | `128.14 MiB` |
