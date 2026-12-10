# Validation Status

Status: Current development validation boundary.

Active phase: Phase D

Latest tagged release: `0.1.0.post1` (2026-12-10).

HPFRACC validation is scoped to research software claims for fractional
operators, deterministic fractional differential equation solvers, differentiable
workflows, and small experimental probabilistic utilities. This page separates
validated v0.1 behavior from provisional or out-of-scope capabilities.

HPFRACC is not clinical, diagnostic, or subject-specific decision software.
Validation here does not establish biological realism or fitness for medical
use.

## Released Features and Current Evidence

The features in this table and the hardening evidence below shipped through
`0.1.0a2`, closing Phase A on the reviewed scope and explicit deferrals
recorded in the [Phase A completion programme](../developer/phase-a-completion.md#ratified-phase-a-deferrals)
and [v0.1.0a2 Report Bundle](reports/v0.1.0a2/README.md). Selected numerical
validation does not promote provisional public APIs to stable.

The [capability/evidence matrix](capabilities.md) consolidates supported
combinations and their transformation, precision and coverage limits. The current
aggregate contains 28 fixed checks, including representative scaled-tail SOE,
stable uniform-weight and bounded prescribed-forcing paths; broader matrices
remain separate evidence.

| Area | Current status | Evidence |
| --- | --- | --- |
| Caputo derivative of constants | Validated for the v0.1 full-history L1 implementation. | Unit tests and `uv run python -m benchmarks.numerical.operator_validation.report`. |
| Caputo power-law references | Validated against analytic `t**power` references with refinement checks. | Unit tests and operator validation report. |
| Observed convergence order | Validated that the Caputo L1 operator attains max-norm order `2 - alpha`, the Grunwald-Letnikov / Riemann-Liouville operator attains first order `O(h)`, and the predictor-corrector solver attains endpoint order `1 + alpha`, by float64 grid-refinement slope estimates. | Unit tests in `tests/unit/test_convergence_order.py` and `uv run python -m benchmarks.numerical.convergence`. |
| FFT-accelerated history convolution | Validated as mathematically equivalent to the full-history reference on uniform grids for Caputo and Grunwald-Letnikov operators, including JIT and autodiff paths. | Unit tests in `tests/unit/test_fft_history.py` and `uv run python -m benchmarks.numerical.history_comparison`. |
| Short-memory history truncation | Validated to stay within a bounded relative error on smooth power-law signals for selected alpha values and window sizes. | Unit tests in `tests/unit/test_history_compression.py`. |
| Sum-of-exponentials kernel compression | Validated to stay within a bounded relative error on smooth power-law signals for selected alpha values and pole counts. | Unit tests in `tests/unit/test_history_compression.py`. |
| Riemann-Liouville correctness | Validated against the analytic RL power-law reference and the decisive constant case (RL of a constant is `t**(-alpha) / Gamma(1 - alpha)`, nonzero, distinguishing it from Caputo). Replaces the earlier tautological RL-equals-GL check. | Unit tests in `tests/unit/test_fractional_operators.py` and `uv run python -m benchmarks.numerical.operator_validation.report`. |
| JAX JIT compatibility | Smoke-tested for representative operators and solver calls. | Unit tests for JIT-compatible operator and solver paths. |
| Input/parameter differentiability | Validated with finite-difference checks for representative operator and solver quantities. | `uv run python -m benchmarks.numerical.gradient_checks` and unit tests. |
| Fractional-order (`alpha`) differentiability | Validated with finite-difference checks across a range of `alpha` for the Caputo, Grunwald-Letnikov, and Riemann-Liouville operators and the predictor-corrector solver endpoint, including a finiteness/JIT smoke test. The operators use a NaN-safe power so the gradient stays finite where a weight raises a zero base. | Unit tests in `tests/unit/test_alpha_gradients.py` and `uv run python -m benchmarks.numerical.gradient_checks`. |
| Vector / per-state fractional orders | Validated for the Caputo, Grunwald-Letnikov, and Riemann-Liouville operators: a per-state order array decouples component-by-component (each component matches the scalar operator at its own order), a uniform vector reproduces the scalar result exactly, the `full` / `fft` / `short_memory` history methods agree, and gradients with respect to the order vector match finite differences (`soe` rejects vector orders; the fixed-step solver remains scalar). | Unit tests in `tests/unit/test_vector_orders.py`. |
| Non-uniform / graded Caputo grids | Validated for the Caputo operator with a `t=` node array: the non-uniform L1 weights reduce to the uniform weights within tested floating-point tolerances on an equispaced grid; analytic power-law errors decrease under refinement; a graded mesh improves accuracy for selected weakly singular inputs; and order-gradients match finite differences. Full-history and scalar-order only; non-`full` history, vector orders, and GL/RL with `t=` raise. `PredictorCorrector` remains uniform-grid; nonuniform solvers are separate configurations. | Unit tests in `tests/unit/test_nonuniform_grids.py`. |
| Scalar linear Caputo FDE refinement | Validated against a truncated Mittag-Leffler reference for selected grids. | `uv run python -m benchmarks.numerical.solver_validation.report`. |
| Non-uniform / graded-mesh Caputo solver (`NonUniformPredictorCorrector`) | Validated agreement with uniform `PredictorCorrector` within tested tolerances on an equispaced grid, Mittag-Leffler refinement on graded meshes, and improved max-norm convergence for selected origin-singular problems; finite initial-state/parameter gradients, JIT consistency, and an `n`-independent graph are tested. Explicit and full-history. Adaptive stepping exists as `AdaptivePredictorCorrector`; SOE-accelerated solver history remains future work. | Unit tests in `tests/unit/test_nonuniform_solver.py`. |
| Implicit Caputo solver (`ImplicitPredictorCorrector`) | Validated Mittag-Leffler refinement at mild rates and bounded decay on a selected stiff linear problem where explicit PECE diverges; a moderately stiff comparison uses a fine-grid self-refinement reference. Linear-dynamics iteration independence, finite initial-state/parameter gradients, and an `n`-independent graph are tested. Full-history and uniform-grid; an adaptive/implicit combination remains future work. These cases do not establish general nonlinear stiffness robustness. | Unit tests in `tests/unit/test_implicit_solver.py`. |
| Adaptive-step Caputo solver (`AdaptivePredictorCorrector`) | Validated that the a-posteriori adaptive solver, which chooses its mesh from a step-doubling (Richardson) local-error estimate, tracks tolerance (the error against a Mittag-Leffler reference decreases as `rtol` is tightened) and earns its keep on the `t^alpha` origin singularity (it clusters nodes near `t=0` and reaches an accuracy a uniform fixed-step grid of several times as many nodes cannot, because the uniform global error stalls). Because it advances with the single full step (no local extrapolation), the realized trajectory is identical to `NonUniformPredictorCorrector` on the realized mesh, so the frozen-mesh gradient equals that solver's gradient there and is finite-difference checked (the step-size controller and accept/reject decisions are not differentiated); `jit` is consistent and the masked-scan graph is bounded by `max_steps` independently of the problem. Correct full-history `O(N^2)` reference; SOE-accelerated history (cheap rejections), dense output, and an adaptive+implicit combination are future. | Unit tests in `tests/unit/test_adaptive_solver.py`. |
| Basic numerical stability checks | Smoke-tested for constant zero response and non-amplifying scalar decay. | `uv run python -m benchmarks.numerical.stability`. |
| Baseline benchmark context | Local CPU-oriented timing rows include backend/platform context. | `uv run python -m benchmarks.numerical.baseline`. |
| Stochastic reproducibility mechanics | Reproducibility with fixed PRNG keys and variation across keys are tested for the additive-noise helper. | Unit tests in `tests/unit/test_probabilistic_phase5.py`. |
| Additive-noise FSDE variance | For the linear additive FSDE (`alpha > 1/2`), the simulated variance matches the analytic variance `sigma^2 * integral [tau^(alpha-1) E_{alpha,alpha}(lambda tau^alpha)]^2 dtau` (Monte-Carlo check) and the sample mean reproduces the deterministic Mittag-Leffler solution. The solver rejects `alpha <= 1/2`. | Unit tests in `tests/unit/test_probabilistic_phase5.py`. |
| Scalar-grid probabilistic calibration behavior | Tested for Gaussian likelihood preference, nearby scalar parameter recovery, normalized posterior weights, posterior-predictive summary shape, and posterior-weighted credible intervals (the band tracks the posterior and stays within trajectory support). | Unit tests in `tests/unit/test_probabilistic_phase5.py` and the calibration example. |
| Runtime provenance capture | Tested for JSON-compatible runtime context and graceful operation without git. | Unit tests in `tests/unit/test_provenance.py`. |

## Hardening Evidence Closed at 0.1.0a2

### Selected Implicit Scientific Acceptance

The [scientific-acceptance policy](scientific-acceptance.md) leaves existing
measurement-audit `--check` semantics unchanged. Its fixed six-case manifest
separates four required-success cases from two explicit rejection controls.
The immutable [pre-repair bundle](audits/scientific-acceptance-2026-11-10/README.md)
preserves the two historical float32 direct weak-decay failures. Following
NUM-004's direct-weight arithmetic repair, eight new CPU/CUDA precision/evaluation
runs preserve 48 raw configurations and pass the unchanged selected policy:
all 32 required-success trajectories are accepted; all 16 negative controls
have `accepted=False`, `policy_passed=True`. The
[repair bundle](audits/num004-direct-precision-2026-11-10/README.md) records the
actual reports, source/artifact digests and host reconstruction. Local Python
3.13.13 full CPU/CUDA suites each pass 850 tests, one performance case deselected,
with confirmed zero process exits. Independent review and remote multi-version
CI/release gates are separate. This is not arbitrary nonlinear/stiff float32
validation or Phase A
closure, and expected rejections are not successful trajectories.

### History Accumulation Hardening

NUM-005 isolates a separate CPU float32 stable-weight stiff-decay failure to
history accumulation, amplified by cancellation with the initial condition.
A bit-matching compiled replay and independent high-precision panel reference
separate that error from coefficient and Newton errors. The shared solver
helper now uses an explicit weighted reduction instead of contraction; no
precision promotion, threshold relaxation, selector or discrete-method change
is involved. Four unchanged focused regressions pass on each CPU/CUDA backend,
and eight new frozen-policy reports retain all 32 required successes and 16
rejected controls. The
[NUM-005 bundle](audits/num005-stable-precision-2026-11-10/README.md)
preserves the failures, decomposition, raw reports and host replay.
Twenty-five additional compatibility cases pass on each backend. Full CPU/CUDA
suites each pass 879 tests with confirmed zero exits and 118 source inputs
unchanged. Their CUDA residual properties differ from the isolated run, while
both pass the unchanged criterion. VAL-007 reproduces the two pairs with
identical f32-only StableHLO/configuration but different optimized reduction
emitters; selection cause and historical emitter identity remain unresolved.
Independent review and source delivery are separate records. This is not
continuous-accuracy acceptance, cross-compilation bitwise reproducibility or
Phase A closure.
The independently reviewed NUM-005 repair is delivered as `7a11d2d`; remote
Python 3.11–3.13 CI, lint, strict docs and the separate performance job all pass
for that exact revision. These records do not validate later source changes.

### Host Metadata Export

API-001 reproduces a JSON-export defect for supported strong scalar-array
orders. The correction normalizes the order only in host-side
`SolverInfo.to_dict()`; stored arrays and numerical JIT/gradient paths are
unchanged. The original two regressions go from RED to GREEN, and 150 targeted
tests pass on each CPU/CUDA backend before final comment/style cleanup. Final
full suites each pass 900 tests, one performance case deselected, with confirmed
zero exits and 119 source inputs unchanged. Source review passes without blocking
findings; tree-specific review and separately verified later evidence are in the
[API-001 bundle](audits/api001-metadata-export-2026-11-11/README.md). This does not
introduce per-state solver support or remove whole-result JIT limitations.

### Input and Grid Validation

`tests/unit/test_solver_input_validation.py` covers finite, strictly increasing
solver grids, uniform spacing at tiny scales, invalid timesteps, and adaptive
dtype normalization. Numeric validation requiring concrete values is eager-only;
compiled callers must supply validated inputs. Whole-result dataclasses are not
registered JAX pytrees: compiled examples return array fields and numeric
diagnostics rather than complete result objects.

### Graded-Mesh Roundoff Checks

`tests/unit/test_graded_mesh_precision.py` compares nonuniform solver weights
against 70-digit mpmath interval-integral references evaluated on the actual
float32/float64 input nodes. It tests positivity, constant/affine moment
identities, series-switch and near-endpoint cases, the Caputo operator's earliest
history contribution, and JIT/order gradients. The shared stable evaluation
retains the original full-history product-integration scheme; it does not imply
general float32 accuracy for arbitrarily graded or long-horizon problems.

### Implicit Residual Diagnostics

`tests/unit/test_implicit_diagnostics.py` checks under-iterated nonlinear
correctors against an independently reconstructed first-step residual, successful
nonlinear convergence with additional iterations, componentwise thresholds,
linear solves, and non-finite/singular solves. Tests cover eager strict-JSON
diagnostics and JIT-accessible status arrays, and verify that changing diagnostic
tolerances leaves the trajectory and its gradients unchanged. This evidence
concerns algebraic residual reporting, not general nonlinear solver robustness
or global error control.

The [nonlinear/stiff audit](implicit-nonlinear.md) adds independent scalar and
coupled manufactured references, exact half-order decay at strong rates, and
host panel-quadrature residual reconstruction. Its 360 measured configurations
separate finite trajectories, reported Newton convergence and continuous error.
Tests add selected nonlinear refinement, rescaling, state/parameter/order
gradients, and a converged-but-negative first-step counterexample. Float32
uniform weight/history precision remains a limitation even after the working-
precision residual converges. The audit's checked command validates complete
measurements, not convergence or accuracy of every configuration.

### Stable Uniform Weight Evaluation

`PredictorCorrector` and `ImplicitPredictorCorrector` now accept the opt-in
`weight_evaluation="stable"`, reusing stable interval moments for the same
full-history coefficients. The default selector remains `direct`; NUM-004 now
evaluates its coefficients with cancellation-safe power differences and positive
binomial series in the working dtype. **Legacy direct floating-point roundoff
is not preserved.** The stable interval-moment route, timestep/Gamma
normalization, Newton updates and tolerances are unchanged.
[Uniform-weight validation](uniform-weights.md) distinguishes its historical
140 coefficient cases and 240 paired implicit configurations from the new
selected repair evidence. Model/accumulation precision and coarse-grid
positivity limitations remain. The separate stochastic kernel is untouched;
stochastic simulation still rejects `stable` until separately validated.

### Adaptive Completion Diagnostics

`tests/unit/test_adaptive_diagnostics.py` checks JIT-accessible completion flags
and output masks, completion on the final allowed attempt, rejected-step budget
accounting, retained prefixes after non-finite trials, initial-data failures,
unrepresentable midpoints, minimum-step tolerance failures, tiny time horizons,
lossy integer-bound conversion (including integer maxima), mixed-precision
initial-state storage, and zero-attempt singleton completion. Existing adaptive
tests retain the
accuracy/refinement and frozen-mesh gradient checks. Operational success is not
a guarantee of global error within `rtol`/`atol`.

`tests/unit/test_integer_time_grids.py` checks wide signed-integer spans against
constant-forcing solver and linear-signal Caputo references, in eager and JIT
execution. Monotonicity checks compare adjacent nodes without subtraction;
positive integer lag/interval differences avoid signed overflow before conversion
to floating point.

### Adaptive Tolerance Calibration Audit

The [independent calibration audit](adaptive-calibration.md) measures scalar
constant/quadratic forcing, exact half-order decay, and manufactured feedback in
float32 and float64. It records global errors at accepted nodes separately from
completion and the trial indicator. Nontrivial-case absolute errors decrease
under the tested tolerance refinements, but reference-scaled errors exceed one.

An exact first-panel quadratic-forcing derivation and executable acceptance
counterexample show that the current indicator is not calibrated to the retained
coarse-step error. The audit preserves numerical solver behavior; controller
correction remains an open Phase A gate. Neither a green audit command nor
operational success certifies the requested global accuracy.

The [startup-scaling follow-up](adaptive-startup.md) validates selected weak-forcing
and autonomous leading coefficients against independent references. It also
records a smooth cubic forcing with zero coarse/fine difference but nonzero
error. Neither an alpha-only multiplier nor replacing the controller exponent
alone resolves that sampling blind spot. The prototype below uses additional
information; its broader validation remains open.

### Experimental Subdivision Prototype

`AdaptivePredictorCorrector(error_estimator="subdivision")` is an opt-in
prototype using additional quarter-step probes, componentwise max normalization,
and bounded step factors. The default remains unchanged. Tests cover rejection
of the cubic blind-spot trial, analytic accuracy, public padding/last-slot bounds,
quarter-only nonfinite and resolution failures, dtypes, and successful JIT/gradient
behavior. The [measured comparison](adaptive-subdivision.md) records 32 completed
scalar runs across two precisions and modes; some global errors still exceed
the reference tolerance scale. This is not promotion to a calibrated solver.

The subsequent scalar [dense runtime audit](adaptive-runtime-dense.md) covers
nonlinear/strong-feedback/long-span cases at approximately matched runtimes and
retains budget failures. The [coupled audit](adaptive-coupled.md) adds 48 complete
float32/float64 runs across orders and component scales, with independent
continuous references, selected frozen-mesh gradients, and a compiled failure
prefix. Neither establishes general efficiency superiority or calibrated error
control; subdivision remains experimental.

### Conditional Bound for Prescribed Forcing

The experimental `BoundedForcing` / `AdaptiveForcingQuadrature` path uses a
caller-supplied global C2 curvature bound to control a full-history nodal
interpolation-error envelope. It includes older panels and conservative relative
scaling. The [derivation and audit](bounded-forcing.md) record 60 completed
float32/float64 configurations with independent continuous references and panel
envelope reconstruction. Every selected reference-scaled error is below one.

Tests cover tolerance refinement, a 70-digit envelope reference, componentwise
and tensor states, nonuniform consistency, JIT/frozen-mesh gradients, failure
prefixes and invalid inputs. Deliberately false curvature and a zero-envelope
roundoff example make the exclusions explicit. The bound assumes prescribed C2
forcing and valid supplied curvature; it excludes roundoff and forcing-evaluation
error. Both classes remain experimental. General state-dependent adaptive FDE
calibration and dense-output bounds remain open.

### Windowed Short-Memory Execution

The [windowed implementation](windowed-history.md) replaces dense short-memory
application with direct finite-kernel convolution and builds only retained
weights. Independent truncated sums, signal-dependent discarded-tail bounds,
analytic cutoff cases, complex signals, vector orders, and input/order gradients
are tested. Local float32 timings and XLA buffer accounting show the measured
forward scaling; they are not peak-memory or accelerator measurements. A native
Windows float64 convolution failure was reduced to pure JAX and avoided by a
shift-and-accumulate scan. The [follow-up](native-convolution.md) records all
diagnostic outcomes and complete float32/float64 benchmark sweeps with the scan.
The native defect's internal cause remains unresolved. Solver histories remain
full; the SOE operator extension is described below.

### Recursive SOE and Scaled-Tail Fitting

SOE operators now apply exponential histories recursively. The optional
`soe_fit="scaled_tail"` uses streamed fitting statistics, normalized nonnegative
tail fitting, an exact lag-zero term, and a positive cumulative-kernel rewrite for
GL/RL. The legacy fit remains available and is still the default fit policy.
Independent fitted-sum, analytic/refinement, conditional error-bound,
input/order-gradient, JIT and constant-response checks are in
`tests/unit/test_soe_recursive.py`.

The [SOE audit](soe-history.md) records 192 complete final accuracy configurations
and 48 final scaling configurations across both precisions. It retains severe
legacy-fit errors and the initial failed float32 scaling experiment, whose
eager/JIT pole inconsistency was corrected without relaxing tolerances. Fixed
poles/iterations do not guarantee a fit tolerance or full-history convergence
order. The full audit matrices remain separate; the aggregate now includes
selected scaled-tail analytic, recurrence and order-gradient checks.

## Provisional Capabilities

The following capabilities exist, but should not be treated as validated stable
research infrastructure yet:

- Numerical behavior for long time horizons or very large state dimensions.
- Stochastic fractional differential equation accuracy beyond the linear
  additive-noise variance check: nonlinear drift, state-dependent
  (multiplicative) diffusion, and `alpha <= 1/2` noise are not validated.
- Broad Bayesian inference workflows beyond scalar-grid Gaussian calibration.
- Performance claims outside the local benchmark context.
- Broader history-compression claims: windowed short-memory and recursive SOE
  have selected forward CPU evidence, not reverse-mode/accelerator peak-memory
  bounds or universal relative-error guarantees. Legacy SOE fitting retains its
  design-matrix cost and documented poor regimes; scaled-tail fitting is an
  explicit opt-in. Solver histories remain uncompressed.
- Biological, neural, EEG, clinical, diagnostic, or subject-specific realism.
- Phase D Increments D1 + D2 infrastructure, benchmarks, and docs on `main`
  (unreleased): `hp.config.ExperimentConfig`, `ExperimentManifest`,
  `run_experiment`, `verify_manifest`, `hp.cli`, dependency-free SVG `hp.viz`,
  `experiments/{configs,scripts,reports,manifests}`, forward-compatible
  multi-device `ADR 0003`, `benchmarks.inference.suite` (`vi_linear_fode`,
  `hmc_linear_fode`, `sbc_conjugate_normal`), `benchmarks.scaling.suite`
  (`sequence_scaling`, `node_scaling`, `batching_efficiency` with compile/steady
  timing and RSS/VRAM accounting), `docs/tutorials/`, and `docs/api/reference.md`,
  verified across CPU and RTX 5070 CUDA 13 in
  `tests/unit/test_phase_d_infra_viz.py` and
  `tests/unit/test_phase_d_benchmarks_docs.py`.
- Experimental pure-Python SVG visualization helpers (`hpfracc.viz`:
  `PlotArtifact`, `plot_trajectory`, `plot_spectrum`, `plot_connectome`,
  `plot_posterior`, `plot_benchmark`), strictly non-clinical and requiring no
  external plotting runtime dependency.
- Phase C C1/C2 experimental prototypes (`hp.brain` `random_modular`,
  `FractionalWilsonCowan`, `PhantomBrain`; `hp.observe` `LinearLeadField`,
  `run`; `hp.metrics` trajectory/PSD/uncertainty/`criticality.report`; and
  `hp.data` `generate_synthetic_eeg`) in `tests/unit/test_phase_c_brain_observe.py`,
  `tests/unit/test_phase_c_metrics_data.py`,
  `tests/integration/test_phase_c_phantom_roundtrip.py`, and
  `benchmarks/criticality/regime_control.py`, which carry model-relative
  analytic, regime-control, and sensitivity checks only and are strictly
  non-clinical.
- Phase B experimental additions (`hp.nn` `NeuralFSDE`, Caputo PINN residuals,
  `GraphCoupledDynamics`, `hp.train` `Trainer`/optimizers/checkpoints, and
  `hp.prob` VI/HMC/diagnostics/sample PPC/SBC) in
  `tests/unit/test_phase_b_models.py`, `tests/unit/test_phase_b_train.py`,
  `tests/unit/test_phase_b_prob.py`, and
  `tests/integration/test_phase_b_roundtrip.py` remain labeled `experimental`
  and cover their tested closed-form and synthetic FODE/FSDE cases only.

## Aggregate Report Coverage

The aggregate includes the original baseline, fixed core-hardening, and eight
history/bounded-forcing extension checks. Run the aggregate or focused reports
as executable checks:

```bash
uv run --frozen python -m benchmarks.numerical.validation_summary --check
uv run --frozen python -m benchmarks.numerical.core_hardening --check
uv run --frozen python -m benchmarks.numerical.history_validation --check
```

Rows cover graded history precision, nonuniform refinement, implicit
convergence/failure diagnostics, adaptive completion/failure/JIT status, and the
selected SOE/stable-weight/bounded-forcing checks described in the methodology.
Intentional solver failures count as passing validation only when the expected
failure is detected. Case configurations and tolerances are recorded per row;
the [methodology](methodology.md#aggregate-validation-harness) defines the scope.
Other features, including broader history acceleration and vector-order behavior,
still rely on their separate tests/reports rather than these new summary cases.

## Required Validation Commands

Run the aggregate validation summary and isolated memory-scaling gate:

```bash
uv run --frozen python -m benchmarks.numerical.validation_summary --check
uv run --frozen python -m benchmarks.numerical.memory_scaling --check
uv run --frozen python -m benchmarks.numerical.memory_scaling --suite crossover --check
```

For local CUDA 13 verification without altering the CPU `.venv`, keep the
separate `--extra dev --extra cuda13` environment (`UV_PROJECT_ENVIRONMENT="$HOME/.local/share/hpfracc/venv-cuda13"`)
and invoke with `JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false`.
SOE non-negative projected-gradient fitting uses a threshold mask
(`candidate <= zeros`) rather than exact `maximum`/`clip` tie comparisons so
reverse-mode `jax.jit(jax.grad(...))` remains consistent under default XLA:GPU
autotuning (`GPU-002`).
Additional minor defect, Phase A gate, and GPU/parallel unit tests live in
`tests/unit/test_experimental_and_minor_fixes.py`,
`tests/unit/test_phase_a_coverage.py`, and
`tests/unit/test_gpu_and_parallel_features.py`.

Run detailed operator and solver reports:

```bash
uv run python -m benchmarks.numerical.operator_validation.report
uv run python -m benchmarks.numerical.solver_validation.report
```

Run component validation checks when detailed rows are needed:

```bash
uv run python -m benchmarks.numerical.gradient_checks
uv run python -m benchmarks.numerical.stability
```

Run the observed-convergence-order report (estimates empirical orders against
the expected `2 - alpha` operator and `1 + alpha` solver rates):

```bash
uv run python -m benchmarks.numerical.convergence
```

Run the baseline benchmark for local timing context:

```bash
uv run python -m benchmarks.numerical.baseline
```

See [Validation Methodology](methodology.md) for report formats, command
options, and provenance capture guidance. See the
[v0.1.0 Report Bundle](reports/v0.1.0/README.md) for the `0.1.0` research release
artifacts, the
[v0.1.0a2 Report Bundle](reports/v0.1.0a2/README.md) for the Phase A closure
candidate bundle (`0.1.0a2`), and the historical
[v0.1.0a0 Report Bundle](reports/v0.1.0a0/README.md) for the original alpha
baseline. The `v0.1.0a0` files must not be relabeled for later releases.

## Interpreting Validation Output

Validation reports write plain CSV to stdout. A passing validation row means the
specific documented case passed its configured tolerance. It does not imply a
general theorem about all fractional systems, all discretizations, all time
horizons, or all hardware backends.

When saving validation artifacts for release notes, save runtime provenance as a
separate JSON artifact next to the CSV output:

```bash
uv run python - <<'PY'
import json
import hpfracc as hp

print(json.dumps(hp.config.current_provenance().to_dict(), indent=2))
PY
```

## Release-Readiness Rule

For every candidate, a v0.1 alpha release should not make a claim unless it is
covered by one of:

1. a unit test;
2. a validation report command;
3. a documented benchmark with runtime context;
4. an explicit provisional/experimental label that limits the claim rather than
   substituting for missing validation.

Local development checks are not an executed release gate. Preserve the source
revision, dirty state, configuration, environment, and report outputs; use the
[candidate checklist](../developer/release-checklist.md) for final clean-source
verification and artifact capture. Phase A closure additionally requires its
remaining roadmap gates, not just passing the aggregate report.
