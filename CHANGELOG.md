# Changelog

## Unreleased

(No unreleased changes yet.)

## 0.1.0.post1

Status: research release (v0.1 packaging/citation post-release), released 2026-12-10.

- Packaging-only PEP 440 post-release of `0.1.0` for initial PyPI publication
  (PyPI permanently reserves previously deleted `hpfracc-0.1.0-*` filenames).
  No numerical, solver, model, or API behavior changes relative to `0.1.0`.
- Update repository Zenodo Concept DOI metadata (`README.md`, `CITATION.cff`,
  `pyproject.toml`) to the automated GitHub-linked Concept DOI
  `10.5281/zenodo.25028960` (first archived at `v0.1.0` as
  `10.5281/zenodo.25028961`).

## 0.1.0

Status: research release (v0.1), released 2026-12-09.

- Add Phase B experimental SciML model and training layers (`hp.nn` and `hp.train`):
  - Implement `hp.nn.NeuralFSDE` (single and `ensemble` trajectories),
    Caputo PINN residuals (`caputo_residual`, `caputo_pinn_loss`,
    `ansatz_pinn_loss` across uniform and graded `t=ts` grids), and
    `hp.nn.GraphCoupledDynamics` (`raw`, `diffusive`, and zero-degree-safe
    `normalized_laplacian` modes with `precision="highest"`).
  - Populate `hp.train` (`Trainer`, `TrainResult`, pure-JAX `sgd`/`adam` with
    Optax-style `(init, update)` duck-typing, `weighted_mse_loss`,
    `trajectory_loss`, `ensemble_moment_loss`, `HistoryCallback`,
    `EarlyStopping`, `NaNGuardCallback`, `CheckpointCallback`, and pickle-free
    `.npz` + JSON `save_checkpoint` / `load_checkpoint`) with lazy JAX loading
    and no new runtime dependencies.
  - Add `tests/unit/test_phase_b_models.py`, `tests/unit/test_phase_b_train.py`,
    and runnable `examples/sciml/` synthetic recovery scripts.
  - Extend `hp.prob` with pure-JAX mean-field Gaussian VI (`fit_vi`,
    `sample_vi`, `VIResult`), multi-chain HMC (`HMCSampler`, `sample_hmc`,
    `MCMCResult`) with dual-averaging warmup adaptation and convergence
    diagnostics (`flatten_chains`, `split_rhat`, `effective_sample_size`),
    sample-based posterior predictive checks (`posterior_predictive_samples`,
    `posterior_predictive_check`, `PPCResult`), and simulation-based calibration
    (`simulation_based_calibration`, `SBCResult`), covered by
    `tests/unit/test_phase_b_prob.py`,
    `tests/integration/test_phase_b_roundtrip.py`, and
    `examples/sciml/probabilistic_vi_hmc.py`.
- Add Phase C Increment C1 experimental brain and observation prototypes (`hp.brain`
  and `hp.observe`):
  - Implement `hp.brain.random_modular` (`Connectome`),
    `hp.brain.FractionalWilsonCowan` (`jacobian`, `precision="highest"`,
    `float32` preservation), and `hp.brain.PhantomBrain` (`dynamics` compatible
    with `hp.solvers.simulate` and `simulate` supporting deterministic and
    stochastic FSDE runs).
  - Implement `hp.observe.LinearLeadField` (`synthetic`, custom
    `source_weights`) and `hp.observe.run` (`deterministic` and `probabilistic`
    sensor noise modes, `ObservationResult`), with non-clinical
    `NON_CLINICAL_DISCLAIMER`, `Provenance`, `tests/unit/test_phase_c_brain_observe.py`,
    and `docs/theory/brain_models.md`.
- Add Phase C Increment C2 experimental metrics, synthetic datasets, benchmarks,
  and phantom-brain demonstration (`hp.metrics`, `hp.data`,
  `benchmarks/criticality/`, `examples/phantom_brain/`):
  - Implement `hp.metrics` (`trajectory_summary`, `power_spectral_density`,
    `psd_slope`, `uncertainty_summary`, `dfa_exponent`, `avalanche_metrics`,
    `branching_ratio`, and `hp.metrics.criticality.report` returning
    `CriticalityReport` with separated point and interval estimates).
  - Implement `hp.data` (`RegimeSpec`, `default_regime_specs`,
    `generate_synthetic_eeg`, and pickle-free `.npz`
    `save_synthetic_dataset` / `load_synthetic_dataset`).
  - Add `benchmarks.criticality.regime_control`,
    `examples/phantom_brain/phantom_eeg_criticality.py`,
    `tests/unit/test_phase_c_metrics_data.py`,
    `tests/integration/test_phase_c_phantom_roundtrip.py`, and
    `docs/theory/criticality_metrics.md`.
- Add Phase D Increment D1 experiment infrastructure, CLI, SVG visualization, and
  multi-device architecture design (`hp.config`, `hp.cli`, `hp.viz`,
  `experiments/`, `ADR 0003`):
  - Implement typed, JSON-hashable `hp.config.ExperimentConfig`,
    `ExperimentManifest`, `verify_manifest`, and deterministic `run_experiment`
    workflows (`"fode_recovery"`, `"probabilistic_vi_hmc"`,
    `"phantom_criticality"`) preserving `float32` under `JAX_ENABLE_X64=1`.
  - Implement `hp.cli` (`python -m hpfracc.cli`: `info`, `run-experiment`,
    `verify-manifest`, `validate`) without eager JAX loading.
  - Implement dependency-free deterministic SVG helpers in `hp.viz`
    (`PlotArtifact`, `plot_trajectory`, `plot_spectrum`, `plot_connectome`,
    `plot_posterior`, `plot_benchmark`) with optional duck-typed Matplotlib
    `ax` hooks, `NON_CLINICAL_DISCLAIMER`, and `Provenance`.
  - Populate `experiments/{configs,scripts,reports,manifests}` with verified
    MVP bundles (`fode_vi_hmc_mvp`, `phantom_criticality_mvp`), add
    `docs/developer/adr-0003-multi-device-sharding.md`, and add
    `tests/unit/test_phase_d_infra_viz.py`.
- Add Phase D Increment D2 benchmark suites, research tutorials, and full API
  reference:
  - Add `benchmarks.inference.suite` covering VI (`vi_linear_fode`), warm-started
    multi-chain HMC + PPC (`hmc_linear_fode`), and conjugate SBC
    (`sbc_conjugate_normal`) with `--check` and `--json` provenance/memory exports.
  - Add `benchmarks.scaling.suite` measuring JIT compile time, steady-state
    median runtime, host RSS/`tracemalloc`, and accelerator `device.memory_stats()`
    across sequence-length (`fft`/`soe`), `PhantomBrain` node-count, and
    `jax.vmap` batching speedup workloads.
  - Extend `hp.cli.validate` (`python -m hpfracc.cli validate --suite ...`) to
    support `numerical`, `criticality`, `inference`, `scaling`, and `all`.
  - Add `docs/api/reference.md`, `docs/tutorials/` (operators/solvers,
    SciML/Bayesian inference, phantom-brain/reproducibility cookbooks), and
    `tests/unit/test_phase_d_benchmarks_docs.py`.

## 0.1.0a2

Status: pre-alpha, released 2026-12-09.

Phase A closure release on the reviewed scope (explicit post-Phase A deferrals
recorded in `docs/developer/phase-a-completion.md` and
`docs/validation/reports/v0.1.0a2/README.md`).

- Harden remaining bare `@` SOE contractions with `precision="highest"` (`NUM-006`),
  avoid XLA:GPU autotuning VJP drops in SOE projected-gradient fitting via
  threshold masking (`GPU-002`), and add chunked checkpointed
  `jax.lax.associative_scan` SOE execution
  (`soe_scan="auto"|"sequential"|"parallel"`), static-order compile-time fit
  folding, `jax.vmap` vectorization in `hp.prob.grid_calibrate_scalar` and
  `hp.prob.posterior_predictive`, `hp.prob.simulate_stochastic_ensemble`,
  accelerator `device.memory_stats()` VRAM tracking + `--suite crossover` in
  `benchmarks.numerical.memory_scaling`, and `tests/unit/test_gpu_and_parallel_features.py`.
- Decompose `hpfracc.solvers.predictor_corrector` into internal `_validation`,
  `_uniform`, `_nonuniform`, and `_adaptive` modules plus a shared lazy-JAX
  `_backend` helper while keeping the public surface and monkeypatch targets
  compatible.
- Fix minor operator, solver, experimental (`hp.prob` / `hp.nn`), and benchmark
  findings (`OP-F05/07/08`, `SOL-03..07`, `C-FND-01..10`): distinguish
  `OperatorInfo.method` and diagnostics per history mode, prevent power-law
  `gamma` overflow for `power >= 171`, harden `caputo` at `n=1` (`NaN`/dtype),
  reject `bool`/non-integral `window_steps` (retaining `<= 0` clamp to `1`),
  protect static `inputs` slicing, enforce `BoundedForcing` `_history_dot`,
  stabilize `NonUniform`/`Adaptive` gamma weights and `history0` promotion,
  fix `weighted_quantile` float32 `q=0/1` and trailing-zero handling, use direct
  weight normalization in `posterior_predictive`, stabilize `simulate_stochastic`
  for `float32` preservation and `alpha > 0.5` gradients, and attach
  `Provenance` / JSON `to_dict()` exports to probabilistic result containers.
- Add `hp.ops.select_soe_poles`, `SOECandidateResult`, `SOESelectionResult`,
  `soe_tol` / `soe_pole_candidates` operator support without silent dense
  fallback, `benchmarks.numerical.memory_scaling --check`, and Phase A unit
  coverage (`test_experimental_and_minor_fixes.py`, `test_phase_a_coverage.py`).
- Add private host-only supplied-trajectory Volterra-defect diagnostics and
  independent exact-input regressions. Checked endpoint-distance interpolation,
  active-panel gaps and per-product range guards repair selected cancellation
  and silent-underflow failures without changing the public solver/runtime,
  dependencies, tolerances or working precision. Fixed-order signed reductions
  can still return false zero under severe cancellation; conditioning/error
  control, numerical enclosures and A1/controller acceptance remain open.

- Normalize supported concrete scalar-array orders to Python floats only in
  host-side `SolverInfo.to_dict()` export. Stored metadata and numerical
  JIT/gradient paths are unchanged; Python-float and missing-order exports retain
  their behavior. This does not add per-state solver orders, whole-result JIT
  support or serialization of arbitrary user-supplied metadata.

- Replace shared solver history contraction with an explicit working-dtype
  weighted reduction. This addresses a demonstrated CPU float32 accumulation
  failure hidden by small internal Newton residuals; the full-history method,
  coefficient evaluation, normalization, selectors and tolerances are unchanged.
  Focused/full CPU/CUDA suites and the frozen scientific-policy matrix pass.
  Captured CUDA reduction-emitter variation is retained as a reproducibility
  limit; no cross-compilation bitwise or general stiff continuous accuracy is
  established. Review and release gates are separate.

- Add a separately named, frozen-case implicit scientific-acceptance report with
  independent continuous-error/residual criteria, explicit required-success and
  expected-rejection roles, exact coverage and corruption checks, raw trajectory
  artifacts and source provenance. Selected CPU/CUDA direct/stable float32/64
  results preserve the pre-repair direct float32 failures as historical evidence.
  After NUM-004, eight new reports pass the unchanged policy: all 32 required-
  success cases are accepted and all 16 negative controls remain rejected with
  passing policy flags. Stable evaluation remains an explicit opt-in; existing
  measurement-audit semantics, selector defaults and runtime dependencies are
  unchanged. Local full CPU/CUDA suites pass; independent review and remote
  multi-version/release gates are separate, not Phase A closure.

- Repair cancellation in the uniform deterministic solver's default direct
  Diethelm weights using `expm1`/`log1p` and positive binomial corrector series in
  the working dtype. The full-history method, normalization, Newton updates and
  tolerances are unchanged; legacy direct floating-point roundoff is not
  preserved. The stable interval-moment route and separate stochastic kernel are
  untouched. Selected independent residual gates pass without threshold
  relaxation; arbitrary nonlinear/stiff float32 accuracy is not established.

- Stabilize uniform deterministic solver Gamma normalization in working precision
  using a differentiable reciprocal-Gamma series on the supported order interval.
  This addresses a CUDA float32 case where a small reported Newton residual hid
  a coefficient-roundoff error against an independent equation. Newton iteration
  counts, residual thresholds, history defaults and discretizations are unchanged.

- Request highest precision for dense operator history and legacy SOE fitting
  matrix products to avoid reduced-precision GPU contractions in selected
  float32 cases.
  Add an independent discrete-sum regression and a Linux x86-64 CUDA 13 optional
  development extra. Selected GPU evidence does not validate all GPU operations.

- Added experimental `BoundedForcing` and `AdaptiveForcingQuadrature` for
  prescribed C2 forcing with a caller-supplied global curvature bound. Adaptive
  product integration checks a componentwise full-history nodal interpolation
  envelope, with conservative relative scaling, masked failure prefixes and
  frozen-mesh gradients. Recorded 60 independent float32/float64 configurations
  and added a fixed aggregate gate (28 rows total). The bound excludes roundoff
  and does not calibrate the general adaptive FDE indicators.

- Consolidated development gates: Ruff is declared and locked, CI uses pinned uv
  and locked dependencies across Python 3.11–3.13, and intentional delayed test
  imports have narrow lint annotations. Package/metadata imports no longer load
  JAX; runtime provenance captures it lazily and records the x64 setting.
  Added seven fixed SOE/stable-weight aggregate checks with corruption tests,
  preserving the CSV schema and previous case names, plus a capability/evidence
  matrix separating supported combinations from validated cases.

- Added opt-in `weight_evaluation="stable"` for uniform explicit and implicit
  Caputo solvers, evaluating the same full-history weights with stable interval
  moments. Recorded high-precision coefficients, paired solver effects, JIT and
  state/parameter/order gradients. Direct evaluation remains default; coarse-grid
  positivity and model/accumulation limits remain. The stochastic helper rejects
  this setting rather than silently ignoring it.

- Added independent nonlinear/stiff implicit validation: scalar and coupled
  manufactured solutions, strong half-order decay, panel-quadrature residuals,
  refinement and state/parameter/order gradients. Recorded all 360 precision/
  grid/strength/iteration configurations, including nonfinite and unconverged
  trajectories. Documented converged-but-negative coarse steps and float32
  uniform-weight roundoff as separate limits; solver updates are unchanged.

- Replaced dense SOE operator application with recursive exponential histories.
  Added the opt-in `soe_fit="scaled_tail"` policy: streamed fitting statistics,
  normalized nonnegative positive tails, exact lag zero, and a cumulative GL
  kernel applied to increments. Legacy fitting retains its original policy and
  remains the fit default; its projected updates now use a bounded JAX loop.
  Added fit-residual metadata, independent analytic/gradient/recurrence checks,
  and recorded accuracy/scaling evidence. Consistent evaluation of static pole
  constants fixes an observed long-float32 eager/JIT discrepancy. Fixed-pole
  approximation floors and poor legacy regimes remain documented limitations.

- Reduced the Windows float64 crash to a pure-JAX batched-convolution probe and
  replaced short-memory's native convolution call with an equivalent lag scan.
  Preserved the truncated sum, complex/per-state support and outer batching;
  added a no-native-convolution regression and retained every diagnostic child
  outcome. New seven-repeat windowed benchmark sweeps complete in both
  precisions. The upstream native defect's internal cause remains unresolved.

- Replaced dense short-memory operator application with direct windowed
  convolution and retained-window-only weights, preserving the explicit
  truncation rule and scalar/per-state order support. Added independent
  truncated-sum/tail-bound, analytic cutoff, complex-signal, JIT and gradient
  checks, plus local float32 forward timing/XLA buffer evidence. SOE remains
  dense; repeated float64 benchmarking hit a native Windows JAX access violation
  recorded separately from passing numerical tests.
- Added a coupled nonlinear adaptive audit across component scales, fractional
  orders, tolerances, estimator modes, and both precisions (48 completed runs).
  Added frozen-mesh state/parameter/order gradient checks and a compiled
  quarter-only failure-prefix regression. Subdivision remains experimental;
  some global reference-scaled errors still exceed one.

- Added experimental opt-in `error_estimator="subdivision"` to the adaptive
  solver: quarter-step probes, maximum componentwise pair discrepancies, and
  bounded-factor step proposals. It detects the tested cubic cancellation while
  retaining coarse PECE states, frozen-mesh gradients, and existing public
  padding/status contracts. The default step-doubling behavior is unchanged.
  Added precision/failure/JIT/gradient regressions and a paired comparison;
  the new indicator remains heuristic, not a calibrated error bound.

- Derived and checked retained-coarse startup scaling for weak power forcing
  and smooth autonomous dynamics, with independent local-series references.
  Added an executable smooth cubic counterexample whose coarse/fine indicator
  vanishes despite nonzero error, plus raw measurements and provenance.
  This follow-up does not change controller behavior; a safeguarded correction
  requires more than an alpha-only multiplier or exponent change.

- Added an independent adaptive tolerance-calibration audit with float32/float64
  exact-solution sweeps and a first-panel quadratic-forcing counterexample.
  Recorded source/environment provenance and separated global error from
  operational completion. Clarified that the step-doubling indicator is not a
  calibrated retained-coarse error bound; numerical controller updates are
  unchanged pending a justified correction.

- Reconciled the roadmap, engineering contract, validation boundary, and release
  checklist: distinguish tagged a1 capabilities from unreleased hardening,
  retain Phase A's open gates, and label the original Phase 2/6 plans as
  historical. Added documentation-status and simulation-signature guards;
  the candidate checklist now requires checked reports and separate evidence.

- Extended the aggregate numerical report with fixed core-hardening cases for
  graded-mesh precision, nonuniform refinement, implicit residual diagnostics,
  and adaptive completion/failure/JIT status. Added the focused
  `benchmarks.numerical.core_hardening` command and opt-in `--check` exit status
  for both reports, preserving existing CSV columns and baseline case names.

- Hardened shared solver time-grid validation: reject non-finite nodes (including
  single-node grids), repeated/decreasing nodes, and non-finite uniform timesteps.
  Uniform-grid rounding tolerances now scale with the actual grid magnitude,
  rejecting spacing mismatches on tiny grids without rejecting valid float32
  grids. The shared checks cover explicit, implicit, and stochastic uniform paths.
- Fixed adaptive integration with integer time bounds and mixed time/state
  precision by keeping mesh buffers and step-size control in a common floating
  dtype. Nonuniform/adaptive weight normalization now respects the history dtype
  when x64 is enabled. Added eager, JIT, and gradient regression coverage and
  documented the boundary between eager validation and traced execution.

- Stabilized nonuniform/adaptive solver and Caputo L1 interval weights on graded
  meshes. Shared power-kernel moments use a bounded binomial series for narrow
  intervals and stable closed forms elsewhere, retaining the original
  full-history schemes without clipping negative weights or forcing float64.
  Added high-precision reference, positivity, moment, endpoint, and autodiff
  regressions, including zero-width trial intervals in completed adaptive scans.

- Added implicit Newton residual diagnostics with configurable `newton_rtol`
  and `newton_atol`, per-step convergence flags/scaled residuals, failure counts,
  and structured warnings. Status arrays remain available under JIT; eager
  diagnostics export non-finite residuals as JSON null with explicit failure
  flags. The fixed iteration count and numerical updates are unchanged.

- Added adaptive completion/failure flags, attempt counts, and a fixed-shape
  output mask, all accessible under JIT. Non-finite trials and step-size failures
  now stop without appending invalid states; exhausted budgets produce structured
  warnings and retain the accepted prefix. Removed premature completion on tiny
  time spans and forced acceptance of over-tolerance minimum steps. The step-size
  failure threshold scales with the integration span; numerical controller
  configuration values must be finite. Lossy integer time-bound conversions
  report precision failure rather than false completion, and history buffers
  preserve initial-state precision when dynamics return a narrower dtype.
- Fixed signed-integer overflow in grid monotonicity/spacing validation and
  nonuniform operator/solver lag calculations, with analytic eager/JIT checks
  on valid integer spans wider than the signed dtype range.

## 0.1.0a1

Status: pre-alpha, released 2026-06-26.

Post-alpha Phase A (harden the numerical core).

- Added an a-posteriori adaptive-step Caputo solver
  `hp.solvers.AdaptivePredictorCorrector`. It chooses its own mesh from a
  step-doubling (Richardson) local-error estimate -- one step of `h` against two of
  `h/2` -- and accepts / shrinks / grows the step to track `rtol`/`atol`, clustering
  nodes where the solution is hard to resolve. (The predictor/corrector difference,
  the usual integer-order estimate, is *not* usable here: because every step
  re-sums the whole history it behaves like the global error and would force the
  step to zero.) `simulate`'s `ts` then supplies only the integration bounds
  `(ts[0], ts[-1])`. It advances with the single full step (no local
  extrapolation), so the realized trajectory is identical to
  `NonUniformPredictorCorrector` run on the realized mesh and the gradient is the
  exact frozen-mesh sensitivity (finite-difference checked); the step-size
  controller and accept/reject decisions are not differentiated (the diffrax
  discretize-then-optimize pattern). The integration runs as a fixed-length masked
  `lax.scan` of `max_steps` iterations, so it stays `jit`-traceable with a bounded
  autodiff graph. On a problem with a weak `t**order` origin singularity it reaches
  an accuracy the uniform fixed-step solver cannot reach even with several times as
  many nodes (the uniform global error stalls). It remains a correct full-history
  `O(N**2)` reference -- rejected steps re-evaluate history; a sum-of-exponentials
  acceleration (cheap rejections, `O(M)` per step), dense output, and an
  adaptive+implicit combination remain future extensions. Added
  `tests/unit/test_adaptive_solver.py`.
- Added a non-uniform / graded-mesh Caputo solver
  `hp.solvers.NonUniformPredictorCorrector`. It uses the variable-step fractional
  Adams-Bashforth-Moulton weights built from the actual node spacings of `ts` (no
  scalar `dt`), so any strictly-increasing time grid is admissible; on an
  equispaced grid it reduces exactly to `PredictorCorrector`. An a-priori mesh
  graded toward `t=0` (`t_j = T (j/N)**r`) restores the convergence the uniform
  grid loses to the solution's weak `t**order` origin singularity. `simulate`
  dispatches on the solver type; the solver stays explicit one-pass PECE,
  full-history, `jit`-traceable with a bounded autodiff graph, and differentiable.
  Added `tests/unit/test_nonuniform_solver.py`. A-posteriori adaptive step-size
  control and an SOE-accelerated non-uniform history remain future extensions, as
  does the implicit solver on non-uniform grids.
- Added an implicit Caputo solver `hp.solvers.ImplicitPredictorCorrector`. It
  solves the fractional Adams-Moulton corrector equation
  `y_n = C + corrector_scale * f(t_n, y_n)` at each step with a fixed-iteration
  Newton solve (seeded by the explicit predictor) instead of the explicit
  one-pass PECE correction, giving a much larger stability region: on a stiff
  linear problem where the explicit `PredictorCorrector` diverges, the implicit
  method stays bounded and tracks the decaying solution. It shares the explicit
  solver's predictor/corrector history weights, stays full-history, fixed-step,
  uniform-grid, `jit`-traceable with a bounded autodiff graph, and differentiable
  in the initial state and parameters; `simulate` dispatches on the solver type.
  Added `tests/unit/test_implicit_solver.py`. Adaptive step-size control remains a
  future extension.
- Added non-uniform / graded time grids to the `caputo` operator. `caputo` now
  accepts a `t=` array of (strictly increasing) time nodes as an alternative to a
  uniform `dt`; exactly one of the two must be given. The non-uniform path uses
  the L1 product-integration weights derived from the actual node spacings, which
  reduce exactly to the uniform `b_k` weights on an equispaced grid and let a mesh
  graded toward `t=0` recover accuracy for weakly-singular inputs. It is
  full-history only and scalar-order only; `history` other than `full`, a vector
  order, and `grunwald_letnikov` / `riemann_liouville` with `t=` all raise
  `NotImplementedError` (GL is a uniform-shift operator with no non-uniform
  analog). Gradients with respect to the order remain validated on the
  non-uniform path. Added `tests/unit/test_nonuniform_grids.py`. The fixed-step
  solver remains uniform.
- Added vector / per-state fractional orders to the `caputo`,
  `grunwald_letnikov`, and `riemann_liouville` operators. The `order` argument now
  accepts a per-state array broadcastable to the trailing state shape in addition
  to a scalar; each state component is differentiated independently (validated by
  a per-component decoupling property), the uniform-vector case reproduces the
  scalar result exactly, and gradients with respect to the order *vector* are
  validated against finite differences. The `full`, `fft`, and `short_memory`
  history methods support per-state orders; `soe` raises `NotImplementedError`.
  Added `tests/unit/test_vector_orders.py`. The fixed-step solver remains scalar.
- Validated gradients with respect to the fractional order `alpha`, promoting
  them from provisional. The operators now build their L1 normalisation and
  weights with `jax.scipy.special.gamma` and a NaN-safe power (instead of
  `math.gamma`), and order validation no longer coerces `alpha` to a Python
  `float` on traced paths (`hpfracc.ops.orders.as_order`), so `jax.grad` flows
  through `alpha` for the Caputo, Grunwald-Letnikov, and Riemann-Liouville
  operators and the predictor-corrector solver endpoint. Added
  `tests/unit/test_alpha_gradients.py`, alpha-gradient rows in
  `benchmarks.numerical.gradient_checks`, and an updated validation status.

## 0.1.0a0

Status: pre-alpha candidate, released 2026-06-10.

- Initial project skeleton.
- Added full-history fractional operators, operator validation, and scaling
  smoke benchmarks.
- Added fixed-step Caputo predictor-corrector solver, solver validation report,
  and minimal fractional ODE example.
- Added aggregate numerical validation summary, finite-difference gradient
  checks, stability checks, and CPU-oriented baseline benchmarks.
- Added experimental `hp.nn.NeuralFODE`, trajectory MSE helpers, pytree SGD, and
  a synthetic fractional ODE training example.
- Added experimental stochastic simulation, scalar-grid Gaussian calibration,
  posterior predictive summaries, and a probabilistic calibration example.
- Added public API stability-tier documentation for the pre-alpha API surface.
- Added runtime provenance capture with `hp.config.current_provenance()`.
- Added Phase 6 alpha release-readiness documentation, validation status
  summary, release checklist, and smoke-tested example documentation.

### Numerical correctness fixes (2026-06-10 core review)

- Added an observed-convergence-order harness
  (`benchmarks.numerical.convergence`, `tests/unit/test_convergence_order.py`)
  verifying the Caputo L1 operator attains max-norm order `2 - alpha`, the
  Grunwald-Letnikov / Riemann-Liouville operators attain first order `O(h)`, and
  the predictor-corrector solver attains endpoint order `1 + alpha`.
- Replaced the tautological Riemann-Liouville-equals-Grunwald-Letnikov check
  with genuine analytic validation: added `hp.ops.riemann_liouville_power_law`
  and the decisive constant case (`t**(-alpha) / Gamma(1 - alpha)`,
  distinguishing RL from Caputo).
- Fixed `hp.prob.posterior_predictive` credible intervals to respect posterior
  weights via a new `hp.prob.weighted_quantile`; previously the bands ignored the
  posterior entirely.
- Re-expressed the Caputo predictor-corrector solver with `jax.lax.scan` over a
  preallocated history buffer for a bounded autodiff graph and tractable
  reverse-mode differentiation; also widened the time-grid uniformity tolerance
  to a ULP-scaled atol so large uniform float32 grids are accepted.
- Derived and validated the additive-noise FSDE noise scaling as a fractional
  Euler-Maruyama scheme with exact per-interval kernel-variance weights
  (validated against the analytic variance by Monte-Carlo); restricted to
  `alpha > 1/2`.
