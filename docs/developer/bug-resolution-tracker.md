# Bug-resolution and learning tracker

Status: Living engineering record; not a release or Phase A completion certificate.

Use this record while investigating and changing HPFRACC. Keep symptoms,
scientific impact, evidence, cause, intervention and verification separate. A
passing regression closes only its declared scope. Preserve failed measurements
and historical evidence instead of rewriting them after a fix.

## Entry policy

- Assign a stable ID and classify the entry as a defect, environment issue,
  validation gap or research limitation. Missing future functionality is not
  automatically a defect.
- Record discovery context, affected paths, observable failure and impact before
  editing. Label untested hypotheses as hypotheses.
- Identify the root cause using a reproducer or independent reference; describe
  the fix and why it addresses that cause.
- Record commands, actual outcomes, source/environment context, regression tests
  and remaining limits. Distinguish local verification from remote CI and release
  sign-off. Add commit/PR references when available.
- Finish with a prevention lesson that is actionable for later development.
  Update an entry when new evidence changes its status; do not erase prior facts.
- Keep credentials, private inputs and local permission/configuration files out
  of this tracker and out of commits.

## Index

| ID | Classification | Issue | Status |
| --- | --- | --- | --- |
| ENV-001 | Environment | Local Python/tooling differed from CPU CI validation context | Resolved locally |
| ENV-002 | Environment / reproducibility | CUDA plugins were outside the project lock and removable by sync | Resolved for the declared CUDA extra |
| NUM-001 | Numerical defect | Reduced-precision GPU dense-history contractions | Fixed; scoped regressions pass |
| NUM-002 | Numerical defect | Reduced-precision legacy SOE fitting contractions | Fixed; scoped regressions pass |
| VAL-001 | Validation gap | FFT/full comparison conflated two independent rounding errors | Fixed for the selected regression |
| ENV-003 | Environment | CUDA-only backend disabled CPU debug callbacks | Resolved by backend configuration |
| NUM-003 | Numerical defect | Float32 Gamma normalization biased an implicit corrector equation | Fixed; independent residual gate passes |
| NUM-004 | Numerical precision defect | Direct float32 history-weight cancellation failed an independent residual gate | Fixed for the selected scope; full local CPU/CUDA suites pass |
| NUM-005 | Numerical precision defect | CPU float32 history accumulation can hide an independent residual failure | Selected-case repair passes full CPU/CUDA suites; review/delivery separate |
| API-001 | Metadata contract defect | Strong array orders prevent plain JSON export of SolverInfo | Host-scope fix; full CPU/CUDA verification passes, review recorded separately |
| VAL-002 | Validation gap | No dedicated FFT order-gradient finite-difference matrix | Selected coverage verified after VAL-004 correction |
| DOC-001 | Documentation | Nonuniform solver missing from API stability table | Fixed |
| SCI-001 | Research limitation | General adaptive tolerance indicator is not a calibrated error bound | Open |
| SCI-002 | Research / validation gap | History selection and measured reverse/peak-memory evidence incomplete | Open |
| SCI-003 | Research / arithmetic limitation | Cancellation-dominated signed reductions can return false-zero private diagnostics | Open; nonblocking only for the scoped range-checking contract, not scientific residual acceptance |
| VAL-003 | Validation semantics | Measurement-integrity checks are insufficient scientific acceptance | Implemented for selected implicit cases; broader gates open |
| VAL-004 | Validation defect | x64-enabled fixture masked nominal float32 FFT execution | Fixed; corrected CPU/CUDA matrices pass |
| VAL-005 | Validation defect caught before commit | Numeric value equality weakened configuration identity | Fixed; strict canonical types and regressions |
| VAL-006 | Evidence documentation | Current citations retained superseded CUDA measurements | Corrected; ten report-to-documentation checks |
| VAL-007 | Evidence bookkeeping / reproducibility scope | Exact isolated/full-suite CUDA residual equality was assumed | Bookkeeping corrected; emitter variation reproduced, selection cause unresolved |
| VAL-008 | Private validation defect | Large finite forcing powers cancelled the defect oracle's gamma ratio | Shared ratio repair; focused CPU/CUDA checks pass, full verification separate |
| VAL-009 | Private validation defect | Global slope jumps erased a graded PL trajectory and history | Selected repair reviewed; later arithmetic findings tracked in VAL-011 |
| VAL-010 | Private validation defect | Intermediate time-power underflow hid a representable scaled contribution | Selected power path rejects; sibling guard repairs reviewed in VAL-011 |
| VAL-011 | Private validation defect | Local interpolation and active basis arithmetic erase representable contributions | Scoped source review and 1,017-case CPU/CUDA suites pass; separate artifact review passed, SCI-003 remains open |
| VAL-012 | Delivery evidence integrity | Stale historical source label and incomplete completion-readback binding | Corrected; 125 integrity/portability controls and independent artifact re-review pass |
| ENV-004 | Environment / delivery | GitHub write authentication was unavailable | Resolved; authenticated push verified |
| OP-F01 | Numerical precision defect | Uniform Caputo L1 weight cancellation and gamma normalization | Fixed; CPU regressions and verification probes pass under x64=0 and x64=1 |
| OP-F02 | Numerical dtype defect | Float32 signal/order promotion under JAX_ENABLE_X64=1 | Fixed; CPU regressions and probes pass across all history modes |
| OP-F03 / SOL-02 | Input validation defect | Complex/empty orders, non-finite dt, and complex time nodes accepted | Fixed; CPU regressions and probes pass without warnings |
| OP-F04 | Operator compatibility defect | Complex inputs rejected in uniform FFT history convolution | Fixed; CPU regressions and probes pass for complex64/complex128 |
| SOL-01 | Contract enforcement defect | Deterministic solvers accepted non-scalar orders with shape corruption | Fixed; CPU regressions and probes pass across all deterministic solvers |
| OP-F05/07/08 | Operator minor defects | Stale history labels/aliases, `power>=171` overflow, `n=1` dtype/NaN, `window_steps` type guard, `_rgamma1p` constant, IEEE-754 `0 * NaN` doc | Fixed/documented; `window_steps <= 0` integer clamp retained per compatibility contract |
| SOL-03..07 | Solver minor defects & split | Static `inputs` slicing, `BoundedForcing` contraction, nonuniform `_rgamma1p`, integer/bool/empty guards, `history0` promotion, module split | Fixed; monkeypatch-preserving facade dispatch verified on CPU |
| C-FND-01..10 | Experimental & benchmark fixes | `weighted_quantile` `f32`/`q=1`, `posterior_predictive` weights, `simulate_stochastic` stability/`f32`/`alpha` AD/type guard, `NeuralFODE` shapes, `Provenance`, `lgamma`/x64 checks | Fixed & covered in `test_experimental_and_minor_fixes.py` |
| A2/A3 | Phase A closure coverage | Tolerance-driven SOE selection (`select_soe_poles` / `soe_tol`), isolated CPU/GPU `memory_scaling`, JVP/VJP & gradient parity | Implemented & verified on CPU and RTX 5070 CUDA 13; `alpha=0.3` 400-iter floor (`~1.7e-3`) recorded |
| NUM-006 | Numerical precision defect (GPU) | Remaining bare `@` SOE contractions vulnerable to TF32 drift on NVIDIA GPUs | Fixed (`precision="highest"`); verified on RTX 5070 wide-feature `float32` matrix vs `float64` reference |
| GPU-001 | Accelerator parallelization & VRAM | Sequential GPU SOE scan bottleneck, unvectorized calibration loops, missing VRAM stats | Fixed (`soe_scan` chunked `associative_scan`, compile-time static SOE folding, `jax.vmap` calibration/ensembles, `device.memory_stats()` & `--suite crossover`) |
| GPU-002 | Accelerator AD / fusion defect | SOE PGD reverse-mode AD corrupted under default XLA:GPU autotuning on RTX 5070 | Fixed (threshold mask `<= zeros` in `ops/_soe.py` and `ops/kernels.py`); verified on CPU and RTX 5070 CUDA 13 |

## ENV-001 — Local development environment and CI context

Discovery: 2026-11-10, local environment audit.

- Symptom: the first aggregate invocation failed with missing `mpmath`; the local
  project environment used Python 3.14, while CPU CI is configured for 3.11–3.13.
  System uv was 0.11.20, versus CI's 0.11.21.
- Impact: validation could stop before exercising the numerical code, and a
  locally green run would not represent the declared CI interpreter matrix.
  Python 3.14 was not prohibited by `requires-python`; this was a validation-
  context mismatch, not proof that Python 3.14 was incompatible.
- Cause: the runtime-only environment lacked optional development dependencies;
  the machine's default interpreter was newer than the CI matrix.
- Fix: synchronize locked `dev` dependencies with managed Python 3.13.13; invoke
  the CI uv version with `uvx --from 'uv==0.11.21' uv` without replacing system uv.
- Verification: `uv pip check`, imports, tests, numerical reports, Ruff and strict
  docs passed in the recorded development environment. Package and runtime
  details are in the [normalization evidence bundle](../validation/audits/gpu-normalization-2026-11-10/README.md).
- Prevention: check the actual interpreter, extras and tool versions before
  attributing an import/environment failure to the numerical implementation.

## ENV-002 — Reproducible CUDA dependencies

Discovery: 2026-11-10, GPU installation and synchronization review.

- Symptom: installing `jax[cuda13]==0.10.1` directly added plugins and NVIDIA
  libraries that were not selected by the project lock. Ordinary project sync
  could remove them; a JAX version alone did not pin CUDA transitive versions.
- Impact: acceleration could disappear after routine environment maintenance,
  and the GPU dependency set was not reproducible from the project alone.
- Fix: add a Linux x86-64 `cuda13` optional extra and deliberately regenerate and
  review `uv.lock`, keeping CPU CI's `dev` selection and existing JAX version.
  Keep CPU and GPU environments separate and select both `dev` and `cuda13` for
  GPU sync/run commands.
- Verification: locked GPU sync preserved the plugins, dependency compatibility
  passed, and JAX detected and executed on the RTX 5070 Laptop GPU.
- Limits: the Python lock does not install or pin drivers/hardware; the declared
  extra does not claim support for every platform.
- Prevention: declare optional accelerator dependencies and use explicit extras;
  do not depend on packages left over from an ad hoc installation.

## NUM-001 — GPU dense-history precision

Discovery: 2026-11-10, float32 GL FFT/full-history regression investigation.

- Symptom: the multi-component GPU comparison failed by about `0.00665` against
  an independent float64 discrete convolution. The FFT path's error was only
  about `2.4e-6`; eager and JIT both exhibited the dense-path problem.
- Impact: the supposed full-history reference could be the less accurate path,
  corrupting fractional derivative values and invalidating reference comparisons.
- Cause: default accelerator matrix-product precision was insufficient for the
  cancellation-sensitive history contraction. The exact low-level arithmetic
  mode was not established; no native FFT defect was demonstrated.
- Fix: request `precision="highest"` for dense uniform/per-feature and nonuniform
  operator history matrix products, without changing the full-history method.
- Verification: independent GL/RL multi-component float32 regressions and the
  original FFT/JIT comparisons pass on CPU/CUDA. See
  `tests/unit/test_gpu_history_precision.py` and `test_fft_history.py`.
- Limits: highest precision is not exact arithmetic and is not a universal
  accuracy guarantee for arbitrary sequence lengths or scales.
- Prevention: compare candidate and reference implementations independently;
  explicitly select appropriate contraction precision in scientific references.

## NUM-002 — Legacy SOE fitting precision

Discovery: 2026-11-10, expanded GPU suite after the dense-history fix.

- Symptom: selected legacy GL SOE cases had relative errors about `0.217` and
  `0.583`, exceeding the existing `0.2` case-specific bound. A well-conditioned
  independent normal-equation probe differed by about `2.57e-5`.
- Impact: the approximation fitted on GPU could depart substantially from the
  already limited legacy-fit evidence.
- Cause: reduced-precision products also affected the fitting Gram matrix and
  projected updates; the history-application fix alone did not cover this path.
- Fix: request highest precision for legacy fitting normal equations and
  projected-gradient products. Preserve the fitting objective, pole policy and
  fixed iteration counts.
- Verification: independent normal-equation regression and existing SOE/history
  tests pass on CPU/CUDA. The focused combined history test matrix passed 112
  cases on each backend at that recorded increment.
- Limits: better arithmetic does not repair ill-conditioning, approximation
  floors or poor legacy regimes; legacy fitting remains an explicitly limited
  default policy, not a tolerance-controlled fit.
- Prevention: trace precision through fitting as well as application and test a
  well-conditioned independent problem before diagnosing approximation quality.

## VAL-001 — Float32 FFT comparison tolerance

Discovery: 2026-11-10, after isolating the dense precision defect.

- Symptom: the scalar GPU full/FFT difference was about `1.02e-5` to `1.20e-5`,
  slightly above a fixed absolute `1e-5` pairwise threshold. Each implementation
  was closer to an independent float64 discrete sum than their mutual difference.
- Impact: a pairwise test could report a defect caused by combined rounding,
  while the separate multi-component defect must not be hidden by a wider bound.
- Fix: retain the strict multi-component regression; add independent host-float64
  discrete-sum assertions for each scalar implementation (`1.5e-5` absolute) and
  use a scoped `2e-5` pairwise bound for that selected float32 case.
- Verification: CPU/CUDA tests pass; float64 `1e-10` equivalence checks remain.
- Limits: these are case-specific arithmetic tolerances, not a general FFT error
  bound or permission to relax unrelated failing checks.
- Prevention: establish independent errors before changing a comparison
  tolerance; record exactly which assertion changed and which protections remain.

## ENV-003 — CPU backend required for debug callbacks

Discovery: 2026-11-10, full CUDA test run.

- Symptom: two executed-work-count tests failed because `jax.debug.callback`
  could not find a CPU device with `JAX_PLATFORMS=cuda`.
- Impact: numerical GPU execution worked, but instrumented tests failed before
  their callback-based work accounting completed.
- Cause: the CPU backend was explicitly disabled, although JAX uses it to stage
  debug callbacks.
- Fix: use `JAX_PLATFORMS=cuda,cpu`. CUDA initialization is still required and
  CUDA remains the default backend; CPU is available for callbacks.
- Verification: both callback tests passed on targeted rerun; recorded full GPU
  suite passed. Documented commands use the corrected setting.
- Prevention: distinguish a GPU default device from a GPU-only backend list;
  test diagnostic/instrumentation paths as well as forward computations.

## NUM-003 — Gamma normalization versus Newton residual

Discovery: 2026-11-10, independent GPU implicit-residual check.

- Symptom: the cubic first-step corrector reported scaled residual `0.03296`,
  but an independent host-float64 reconstruction measured `1.79460` against the
  unchanged limit of one.
- Impact: algebraic convergence of the rounded working equation was mistaken
  for accuracy relative to the intended discrete equation.
- Cause: general-purpose CUDA float32 Gamma evaluation shifted the corrector
  normalization by approximately `-1.27e-6` relatively. Actual float32 order
  rounding was included in the reference and was not the main cause. Additional
  Newton iterations did not remove the coefficient bias. Constant-folded and
  dynamic-order JIT evaluations could differ.
- Fix: use a JAX-native reciprocal-Gamma series on the supported order interval
  and derive the corrector scale by recurrence. Do not change Newton iteration
  counts, diagnostic tolerances, independent thresholds or global x64 settings.
- Verification: the independent residual falls to `0.0783186`, while the reported
  value is `0.0247206`; both CPU/CUDA 28-row aggregate checks pass. Constants,
  values, order derivatives, eager/JIT behavior and dtype preservation have
  independent regression coverage in `tests/unit/test_solver_normalization.py`.
  Raw data, source hashes and complete recorded baseline suites are in the
  [normalization bundle](../validation/audits/gpu-normalization-2026-11-10/README.md).
- Limits: the normalization fix is not a global integration-error bound or a
  guarantee of positivity/nonlinear stiffness robustness.
- Prevention: reconstruct residuals independently of production coefficients;
  test strong float32 orders dynamically under JIT, not only constant-folded
  examples, and distinguish coefficient error from iteration error.

## VAL-002 — Dedicated FFT order-gradient coverage

Discovery: 2026-11-10, Phase A acceptance audit.

- Symptom: the capability matrix explicitly identified missing dedicated FFT
  order-gradient finite-difference evidence.
- Impact: full-history order-gradient evidence could not automatically justify
  corresponding FFT or per-state claims.
- Fix: add a selected Caputo/GL/RL matrix with scalar/per-state orders,
  float32/float64, eager/JIT gradients, finite differences and full-history
  derivative comparisons; update only the supported evidence claims.
- Initial verification: 24 cases passed separately on CPU and CUDA in
  `tests/unit/test_fft_order_gradients.py`. Review subsequently found the nominal
  float32 cases promoted forward computation to float64; those initial passes
  do not establish float32 execution coverage. See VAL-004 for correction.
- Limits: odd/padding-sensitive lengths, broader broadcasting, JVP/VJP and
  scheme-specific sensitivity/convergence work remain in the Phase A programme.
- Prevention: track differentiation coverage by history, dtype and order shape;
  passing one path is not coverage of all implementations.

## DOC-001 — Nonuniform solver stability assignment

Discovery: 2026-11-10, independent candidate audit.

- Symptom: the exported `NonUniformPredictorCorrector` was omitted from the
  canonical API stability table despite being described elsewhere.
- Impact: the public contract was incomplete and could obscure its provisional,
  scalar-order, full-history boundary.
- Fix: add the existing solver to the table without promoting its tier or adding
  capabilities.
- Verification: 11 documentation consistency/status guards and strict MkDocs
  build pass.
- Prevention: reconcile exported symbols, capability descriptions and stability
  assignments whenever reviewing public-surface changes.

## VAL-004 — Fixture-induced precision promotion

Discovery: 2026-11-10, independent pre-commit review of the FFT order-gradient
matrix; reproduced independently on CPU before accepting a fix.

- Symptom: with the x64 fixture enabled, strongly float32 inputs and orders
  produced float64 FFT/full outputs and a float64 objective, while differentiation
  still returned a float32 order gradient. The existing gradient-dtype assertion
  therefore passed without validating float32 forward execution.
- Impact: the proposed float32 coverage claim was unsupported even though the
  initial 24-case matrices were green. The original 713-test normalization bundle
  predates this matrix and is preserved unchanged.
- Cause: JAX default-dtype weight/padding construction promoted the computation
  when the shared fixture enabled x64 unconditionally. Declared input dtype is
  not necessarily the effective computation dtype.
- Fix: add forward-output/objective dtype assertions first, then scope x64 off
  for float32 and on for float64 outside JIT, restoring the prior setting
  afterward. Numerical tolerances and finite-difference steps are unchanged.
- Verification status: reproduction confirmed all three operators had float64
  forward/objective outputs with x64 enabled and float32 outputs with it disabled.
  The new assertions first produced 12 failed/12 passed cases. After correction,
  all 24 cases passed on each CPU/CUDA backend, with forward/objective and
  gradient dtypes checked. Replacement full suites passed 737 tests on each
  backend, one performance case deselected, with both process exits zero.
  Independent review approved tree `a7b1ac4e2d1b3cbab24d83124637157a448d9299`,
  subsequently committed as `ec75960`. The two pre-review
  full-suite processes were deliberately stopped as superseded, not reported
  as successful checks. Raw red/green results and corrected source/runtime
  provenance are preserved in the [FFT precision bundle](../validation/audits/fft-order-gradients-2026-11-10/README.md).
- Prevention: assert effective forward/objective dtypes as well as input and
  gradient dtypes; test each precision mode explicitly rather than inferring it
  from parameter labels.

## ENV-004 — GitHub write authentication

Discovery: 2026-11-10, authorized push preflight.

- Symptom: public fetch/API reads succeeded, but an HTTPS push dry run failed
  because a username could not be read with prompts disabled. A read-only SSH
  probe with strict host checking also failed because no trusted GitHub host key
  was configured.
- Impact at discovery: local review and commits could proceed, but a remote push
  and candidate CI verification were blocked by the authentication setup.
- Cause: public read access does not establish authenticated repository write
  access; neither tested transport supplied a usable authenticated path.
- Resolution: the user completed their trusted GitHub authentication workflow.
  `gh auth status` and the push dry run succeeded; `ec75960` was pushed to
  `origin/fix/phase-a-gpu-hardening` and the exact remote SHA was verified using
  `git ls-remote`. No credentials were requested in chat or manually extracted
  from stores; no remote URL, SSH host key or key generation workaround was
  applied. [Remote CI](https://github.com/dave2k77/hpfracc/actions/runs/42880342249)
  was observed in progress; its result is not implied by authentication or the
  local test passes.
- Prevention: test write access with a non-mutating push preflight early, and
  never infer push permission from a successful public fetch.

## Open findings and next work

### SCI-001 — General adaptive error calibration

The default step-doubling and optional subdivision indicators share old-history
error and have documented underestimation/cancellation counterexamples. The
bounded prescribed-C2-forcing method does not establish calibrated nonlinear
feedback control. Impact: completion and decreasing errors cannot be interpreted
as an accuracy guarantee. Resolution requires a justified scoped error-control
contract and independent evidence, or explicitly reviewed scope deferral; more
passing sweeps alone are insufficient. See the [Phase A programme](phase-a-completion.md).

- Reconstruction finding: a checked one-panel PECE feedback example differs from
  the fractional integral of its corrected-state RHS interpolant by
  -0.0099770623402870312. This is an 80-digit mathematical design check, not a
  newly observed production regression. PECE corrects with the predictor RHS,
  then stores the corrected RHS; that fractional reconstruction need not pass
  through the actual stored state. Ignoring the nodal mismatch could invalidate
  a proposed error certificate.
- Intervention: preserve a [private Volterra-defect design and feedback tracer](../validation/audits/a1-defect-design-2026-11-11/README.md).
  The design uses a continuous reconstruction through stored states and retains
  all old-panel defect/propagation contributions. The scalar constant-candidate
  helper demonstrates nonzero feedback propagation; it is not a controller or
  general supplied-trajectory enclosure implementation.
- Verification: independent high-precision checks reproduce, the missing-helper
  feature test goes RED to GREEN, and 15 private tests pass. Independent review
  reproduces those tests and 27 additional scalar probes. Five intentionally
  incorrect shortcut assertions fail as design negative controls, not production
  failures. The original nondiscriminating old-panel fixture and its versioned
  preimplementation correction are both retained.
- Limits and prevention: artifact review passes only for the explicit private
  diagnostic; A1 acceptance remains false. Verified arithmetic, complete
  continuum-defect enclosures, nonlinear/stiff propagation, acceptance matrices
  and reviewed controller/JAX integration remain open. Check which trajectory
  an oracle actually encloses; never promote high-precision agreement or a raw
  unpropagated defect into total working-precision certification.
- Subsequent implementation: the [supplied-trajectory diagnostic](../validation/audits/a1-trajectory-defect-2026-11-11/README.md)
  evaluates the complete PL/affine-power defect and signed continuum-cell model
  ranges without changing any library runtime or controller. Five actual feature
  RED/GREEN cycles are retained. After VAL-008/009/010 hardening, 81 focused cases
  pass in each CPU/CUDA process. Diagnostic arithmetic is host float64, including when
  represented float32 solver outputs are supplied; this is not GPU-kernel or
  float32-diagnostic arithmetic evidence. Full-suite/review records are separate.
- Arithmetic finding: an independent fixed positive-width cell for `Y=0`,
  `A=0`, `q=1`, half order misses the true endpoint residual by approximately
  `1.53e-17` using ordinary float64 natural-extension arithmetic. Root cause:
  nearest-rounded gamma, powers, coefficients and sums do not meet the exact
  inclusion theorem's enclosing-arithmetic premises. Impact: even an
  exact-arithmetic enclosure formula is not a numerical error certificate.
- Applied guardrail: name the outputs model ranges, keep both verification/
  certification flags false, fail explicitly on invalid/nonfinite inputs or
  cell-work exhaustion, and preserve the under-enclosure as a limitation
  regression. No arbitrary padding, tolerance relaxation or global x64 repair
  is substituted. Verified arithmetic and feedback propagation remain open;
  preventing a false claim does not fix the arithmetic limitation itself.

### SCI-002 — Approximation selection and memory evidence

Fixed SOE poles/iterations do not certify a requested error budget; forward
recursive state size does not describe reverse-mode or measured peak memory.
Impact: accuracy-preserving efficiency claims remain incomplete. Resolution work
must separate fitting/application/gradient costs, record unattainable budgets,
and measure rather than infer memory. Existing conditional bounds and CPU
compiler-accounting artifacts remain valid only within their declared scope.

### VAL-003 — Scientific acceptance versus integrity

Some audit `--check` policies intentionally validate complete, coherent
measurements, not continuous accuracy or successful integration in every row.
Impact: a green audit process can be misread as a scientific accuracy gate.
Preserve those existing semantics and add a separately named scientific policy
with independently defined required-success/error criteria, expected-failure
classification, exact coverage and corruption sensitivity. This is the next
Phase A work package; it does not change the meaning of the existing reports.

Implementation started 2026-11-10 in
`benchmarks/numerical/scientific_acceptance.py`. The first regression uses the
existing independent half-order decay oracle: a finite, Newton-converged coarse
float64 trajectory has dimensionless error above 0.3 despite an acceptable
independent algebraic residual. The new decision rejects it. Separate real
regressions reject nonfinite and finite under-iterated trajectories.

- Fix: a [separate frozen policy](../validation/scientific-acceptance.md) defines
  exact required-success and rejection-control coverage, continuous-error
  budgets and strict reported/independent residual requirements. Decisions and
  booleans are recomputed, not trusted from supplied result flags. Multiple
  rejection reasons are retained; invalid measurements cannot pass as expected
  numerical failures. Original measurement-report semantics remain unchanged.
- Verification so far: observed red/green cycles, 81 focused CPU tests and 103
  focused CUDA tests pass, both processes exited zero. Deliberately corrupted
  metrics/flags/metadata are regression inputs, not benchmark data. Eight
  executable reports preserve 48 measured configurations: 30 accepted
  required-success trajectories, two required-success failures and 16 correctly
  rejected controls. Both direct float32 gates exit one; six other report
  variants exit zero. Raw trajectories/diagnostics reconstruct every reported
  row and decision on the host; all 61 source-input hashes per run and all
  manifest/CSV/NPZ digests match. See the
  [development evidence](../validation/audits/scientific-acceptance-2026-11-10/README.md).
- Review correction: the inherited float32 accuracy evidence used stable, not
  direct weights. Evaluation mode is now an explicit manifest dimension, with
  no automatic stable substitution. New float32 nonlinear budgets are labelled
  policy choices, not borrowed evidence. Fully coherent fabricated data cannot
  be authenticated by a row-only checker; raw arrays/digests support numerical
  reinspection, not execution attestation.
- Additional verification: the replacement full CPU suite passed 818 tests,
  one performance case deselected, with process exit zero. Ten later
  documentation-consistency checks are not counted in that run; all 21
  documentation/status guards pass separately. Initial review found only
  documentation drift (VAL-006), corrected against the final measurements.
- Remaining: the default direct precision limit is separately tracked as
  NUM-004. Adaptive calibration, broader nonlinear/stiff scope and release
  sign-off remain open Phase A work; local passes do not imply new remote CI.
- Prevention: freeze configuration-specific criteria before measurements, test
  corruption and exact coverage, and report accepted trajectories separately
  from verified rejection controls and measurement integrity.
- Evidence-handling lesson: raw pytest failure XML contains trailing whitespace
  that triggered `git diff --cached --check`. Preserve red JUnit as gzip with
  verified raw/compressed hashes instead of stripping historical evidence or
  disabling repository-wide whitespace checks.

### VAL-005 — Canonical configuration identity

Discovery: 2026-11-10, pre-review corruption testing of the new policy. This was
caught in development before the policy was committed or published.

- Symptom: Python/dataclass equality treated boolean `True` as strength `1.0`
  and floating `129.0` as integer node count `129`. Four new mutation cases
  passed the original configuration comparison instead of failing closed.
- Impact: a forged or malformed manifest/measurement could appear to match
  the fixed protocol even though its canonical types differed. Immutability
  and value equality were not sufficient configuration identity checks.
- Cause: field and dataclass equality compare numeric values across these
  types. Earlier strict boolean-result tests did not cover configuration fields.
- Fix: match both exact canonical field types and values against the separately
  authoritative manifest, for specifications and measurement identities; keep
  explicit boolean-result checks and decision recomputation.
- Verification: four expected failures in the 81-case CPU regression, then all
  81 focused CPU and 103 targeted CUDA tests pass with zero process exits.
  Archive the pre-correction reports/source snapshots and regenerate all eight
  reports after the fix; host/raw/hash verification still preserves the two
  scientifically failing direct float32 cases. The earlier full CPU run was
  stopped as superseded; its pytest summary is not final process-exit evidence.
- Limits: type/coverage/digest checks are not authentication of fully coherent
  fabricated observations; raw-data reconstruction and scope disclosure remain
  necessary. The replacement full CPU suite passed 818 tests; later
  documentation guards are recorded separately, not counted in that run.
- Prevention: test Python numeric coercion edge cases in scientific metadata,
  not just modified numerical values or truthy result flags.

### VAL-006 — Current-outcome citations drifted after regeneration

Discovery: 2026-11-10, independent review of staged tree
`26d778a342224cf24877bbf3d0df4ce217876404`; no numerical-code or security blocker
was found, but the current-evidence citations did not match the final bundle.

- Symptom and impact: two rounded README cells and two full-precision CUDA
  citations in NUM-004 still used the pre-type-guard report values. Scientific
  decisions were unchanged, but the displayed measurements had the wrong
  evidence identity. Historical values remain valid only for their archived run.
- Cause: reports were regenerated after the configuration-type fix while
  manually copied outcome text retained the previous CUDA measurements.
- Fix: derive current values from the final bundled JSON; retain the old
  reports/source snapshots unchanged. Add ten lightweight checks comparing
  every README outcome/exit code, verification summary and current NUM-004
  CPU/CUDA residual citations against the actual report rows.
- Verification: four failed/six passed checks against stale citations, then
  all 21 documentation/status guards pass. The numerical inputs and all 61
  source hashes per report remain unchanged. Red/green evidence is archived
  alongside the initial failed review and the full-suite record.
- Prevention: regenerate all displayed outcomes from the final evidence set
  after a rerun, and test the publication surface as well as raw artifacts.

### NUM-004 — Direct float32 history-weight cancellation repair

Discovery: 2026-11-10, the new separately named scientific-acceptance gate;
consistent with the older direct-weight limitation, not a new solver regression.

- Historical symptom: the pre-repair 257-node, order-0.5, strength-1 decay case
  reported Newton convergence and met its 1e-3 continuous-error budget, but its
  independent maximum scaled residuals were 12.453928382961097 on CPU and
  8.497625302550595 on CUDA, above the frozen threshold of one. These remain
  historical failures in the immutable
  [pre-repair bundle](../validation/audits/scientific-acceptance-2026-11-10/README.md),
  not measurements of the repaired arithmetic.
- Impact: small trajectory error and a converged reported equation do not imply
  an independently converged product-integration equation. Stable-path or older
  aggregate passes cannot establish default-path acceptance.
- Evidence-backed cause: the original direct power-difference formulas suffer
  working-precision cancellation. The archived dynamic-JIT CPU probe at step 256
  compares five positions with the existing 70-digit interval-integral oracle:
  legacy direct corrector max relative error was 0.0019559953760854842 versus
  5.843177619535567e-08 for stable evaluation. This probe diagnoses the original
  arithmetic; it is not a current coefficient measurement.
- Applied repair: `_pece_weights` evaluates the same Diethelm coefficients with
  an `expm1`/`log1p` predictor and positive binomial corrector series, in the
  working dtype. Boundary degrees 28/56 and 14/28 interior even terms bound
  exact-arithmetic truncation below float32/float64 epsilon. Inactive operands
  are finite before selection, including singleton/masked cases. See
  [uniform weights](../validation/uniform-weights.md) for the bounds and limits.
  The full-history discretization, default `direct` selector, timestep/Gamma
  normalization, Newton updates and tolerances are unchanged. **Legacy direct
  floating-point roundoff is not preserved.** The explicit `stable`
  interval-moment route and separate stochastic kernel are unchanged.
- Selected verification: two pre-repair regressions failed on each CPU/CUDA
  backend; source checkpoint and raw red evidence are retained in the
  [NUM-004 repair bundle](../validation/audits/num004-direct-precision-2026-11-10/README.md).
  Its eight finalized reports all pass the unchanged `implicit-scientific-v1`
  policy: all 32 required-success trajectories are accepted, and all 16 negative
  controls have `accepted=False`, `policy_passed=True`. Current direct independent
  maximum scaled residuals are 0.016331607987060983 on CPU and 0.01743271498279139 on CUDA,
  below the unchanged limit of one. Current stable residuals are
  0.052358017489466745 on CPU and 0.01643224778294578 on CUDA.
  These two stable values are unchanged from the archived baseline. Host replay
  verifies the 48 raw configurations, protocol/artifact digests and 61 source
  hashes per report; this is not universal scientific acceptance.
- Verification completion: both captured-source full CPU/CUDA processes exited
  zero with 850 passing tests and one performance case deselected per backend.
  Both backends also passed the 187-test
  existing selection and the 14-test expanded precision/gradient selection.
  Independent final review and remote CI are recorded separately from these
  local runs; neither release nor Phase A closure is inferred.
  No general arbitrary-nonlinear/stiff float32 accuracy claim follows. Working-
  precision model evaluation, normalization and accumulation still matter, and
  neither evaluation cures the coarse-grid stiff-decay positivity/inaccuracy
  control. Phase A remains open.
- Prevention: always identify weight evaluation and effective precision in
  numerical claims, and verify against an independently evaluated equation
  rather than only the residual of the computed working-precision weights.
- Evidence-drift prevention: derive current citations from the final bundled
  JSON rows after reruns, preserving superseded evidence unchanged. The docs
  consistency regression keeps all eight historical README checks, adds eight
  repair-bundle outcome checks, and binds this entry's two current paired
  residual claims and their evidence attribution to the new bundle.

### NUM-005 — Stable float32 stiff-case independent residual disagreement

Discovery: 2026-11-10, while preserving the historical stable-versus-legacy
comparison during the NUM-004 repair.

- Symptom: for CPU float32 half-order decay, strength 30, 257 nodes, eight
  Newton iterations, `rtol=1e-5`, `atol=1e-7`, the explicitly selected stable option
  reports convergence but its independently reconstructed maximum scaled
  residual is 1.1998344389138271, above one. This was identical before and after
  NUM-004; that repair left the stable kernel and history contraction unchanged.
- Impact: the historical improvement relative to legacy direct arithmetic is
  real, but does not establish an absolute independent residual pass. This
  exploratory case is outside the frozen six-case matrix and provides no
  continuous-accuracy acceptance or general stiffness guarantee. NUM-004's
  selected success must not be generalized to this different configuration.
- Initial cause assessment at the NUM-004 checkpoint: working-precision
  coefficient, model and accumulation roundoff were hypotheses, not an
  established complete explanation.
- Historical NUM-004 intervention: preserve the comparison using an explicitly frozen
  legacy evaluator, retain the unchanged 5% relative-improvement assertion, and
  separately require the repaired direct result's independent residual to be
  at most one. No stable-path arithmetic or tolerance has been changed.
- Verification: the archived
  [float64-reference observation](../validation/audits/num004-direct-precision-2026-11-10/stiff-residual-float64-reference.json)
  records the before/after runs. Legacy direct residual 673.7955854875966 becomes
  0.20526358291781596; the stable value above is unchanged. The corresponding
  updated regression passes in both 187-test CPU/CUDA selections.
- Instrumentation correction: the first exploratory caller did not cast states
  to host float64 before the half-decay RHS. It is explicitly superseded in
  `stiff-probe-history.json`; original files remain unchanged. Frozen-policy
  collectors already cast reference states and all eight reports are unaffected.
- Boundary: this limitation was not silently accepted, deferred from Phase A,
  or fixed by NUM-004. The selected algebraic repair below does not establish
  continuous accuracy or general stiff-solver robustness.
- Prevention: compare independently evaluated absolute criteria as well as
  relative improvement, and establish the reference dtype before evaluating
  the RHS rather than promoting an already rounded residual afterwards.
- Pre-repair evidence: the source checkpoint is `415fc21`; its 116 numerical,
  benchmark and test inputs are archived before this repair attempt. The exact
  CPU case fails the new unchanged residual-at-most-one regression, whereas
  the CUDA control already passes at 0.23292174906264487. A separate dyadic
  scalar-history example loses a representable aggregate of small terms with
  the original contraction; trailing state axes change the rounding behavior.
- Controlled counterfactual: requesting highest dot precision leaves CPU/CUDA
  results unchanged. Replacing only history contraction with an elementwise
  weighted reduction lowers the CPU stable-case residual to 0.2770276016181242,
  with coefficients, normalization, dtype, Newton settings and thresholds
  unchanged; the measured CUDA case is unchanged. Raw red/control XML, exact
  test/probe sources and measurements are retained in
  `docs/validation/audits/num005-stable-precision-2026-11-10/`.
- Confirmed cause: independent analysis reproduces worst step 209 bit-for-bit
  using the public trajectory and a matching compiled replay. History product
  and reduction error contributes 1.1270974033428172 units of the independent
  tolerance; stable coefficient error contributes 0.022570372065334462 and
  Newton's runtime-equation error 0.0021260254540220965. The signed decomposition
  reconstructs the failing residual; 80-digit panel integration confirms it.
  Sequential float32 summation reproduces the observed dot, while highest dot
  precision has no effect. Cancellation with the initial condition amplifies
  history error; the final known-term operation's own rounding is small.
- Applied repair: `_history_dot` now broadcasts weights over trailing state axes
  and uses an explicit weighted array reduction. This changes floating-point
  accumulation, not the full-history discretization, coefficients, normalization,
  selector defaults, working dtype, Newton iterations or acceptance thresholds.
  It covers the shared uniform explicit/implicit, nonuniform and adaptive paths.
- Verification so far: the unchanged four-case regression file passes on CPU
  and CUDA (four tests each). Before the fix, CPU had two failures/two passes;
  CUDA already passed all four controls. Eight new frozen scientific-policy
  reports preserve 48 raw cases: all 32 required successes are accepted and all
  16 negative controls remain rejected. `verification.json` replays every case,
  exact backend/dtype/mode coverage, manifests, CSVs and source/artifact hashes.
- Additional checks: CPU/CUDA aggregate (28), hardening (12) and history (8)
  gates pass with zero exits. A newly built wheel passes isolated, hash-locked,
  runtime-only CPU import/JIT/float32 objective-gradient and selected independent
  residual smoke checks, including the stable stiff case; see the bundle's
  `additional-gates.json` and `installed-wheel-smoke.json`.
- Compatibility: 25 additional cases pass on CPU and CUDA, covering signed and
  mixed-scale histories, trailing shapes, real/complex private-helper dtypes,
  analytic JVP/VJP and finite differences, dynamic-order JIT stiff controls and
  shared uniform/nonuniform/adaptive paths. Original tests and production bytes
  are unchanged; eight raw evidence files and their digests are retained in
  `compatibility/` and `compatibility-manifest.json`. This does not establish
  public complex implicit support or general adaptive accuracy.
- Full-suite progress: CPU and CUDA each pass 879 tests, one performance case
  deselected, with confirmed zero exits and all 118 numerical/benchmark/test
  inputs unchanged. Raw XML and readback verification are retained. VAL-007
  records differing isolated/full-suite CUDA residuals, both below one, and
  their reproduced compilation-path difference. These measurements were
  collected on uncommitted source; independent review and delivery are separate
  records, not Phase A closure. The prior NUM-004 commit's remote
  Python 3.11–3.13 CI is separately verified successful in `prior-commit-ci.json`.
- Instrumentation lesson: returning intermediate weights or adding debug
  callbacks changed fusion and made the unfixed public case appear to pass.
  Require a bit-for-bit match to the original public trajectory before using
  an instrumented trace to attribute roundoff. The complete matching replay,
  basis-coefficient decomposition and counterfactuals are preserved verbatim in
  `independent-analysis.tar.gz`, with 42 file digests in its manifest.
- Delivery follow-up: the independently reviewed repair is committed and pushed
  as `7a11d2d`. Remote run `42971612268` is now read back successful for that
  exact SHA: Python 3.11–3.13, lint, strict docs and the separate performance job.
  The readback is retained in the subsequent API-001 bundle, not retroactively
  relabelled as evidence for the later metadata changes. Phase A remains open.
- Citation prevention: retain NUM-004 values as checkpoint-specific history and
  publish the changed NUM-005 weak-case values separately. The archive replay
  checker first failed on the missing current-evidence section, then binds all
  eight new weak/stiff table entries to their measured reports. Numerical and
  test source bytes are unchanged by this documentation guard.

### VAL-007 — Exact cross-context CUDA residual comparison

Discovery: 2026-11-11, while reconciling completed NUM-005 full-suite artifacts.

- Symptom: a new post-run bookkeeping assertion required exact equality between
  properties from the isolated 25-case compatibility file and the full suite.
  CUDA stable/direct values were 0.23292174906264487 / 0.24529762807235306 in
  isolation and 0.22442286756041424 / 0.2788388698063575 in the full suite.
  CPU values were identical across the two contexts.
- Impact: the extra reconciliation assertion failed after both actual suites
  had already passed 879 tests with zero exits. This is not a pytest failure or
  a failed independent-residual criterion: every recorded value is below the
  unchanged limit of one, with strong float32 forward/objective assertions.
- Established bookkeeping cause: exact cross-context equality was an additional,
  unsupported predicate, not the frozen scientific acceptance criterion. At
  discovery, config leakage and compilation effects were hypotheses; the
  bounded follow-up below distinguishes observed mechanism from unresolved
  emitter selection.
- Intervention: retain both raw XML datasets, the failed postcheck source/error,
  and context-labelled properties in `full-suite-verification.json`. Check exact
  source/test identities and each observation against the same residual limit;
  do not overwrite one observation with the other or relax a scientific budget.
  No production or test-source change is made for this observation.
- Bounded follow-up: both pairs recur under identical target-only commands.
  Captured StableHLO/configuration are identical and operations f32-only, with
  no dot; optimized history reductions differ between Triton and native
  emitters. Five replays per executable are bitwise stable. Parent host replay
  reproduces all four residuals; maximum trajectory differences are below 1e-7.
  Ten bounded pytest processes pass 66 executions with actual zero exits. The
  74-file archive and manifest retain IR, states, commands, logs and XML.
- Limits: collection breadth, preceding tests and verbosity do not uniquely
  determine the pair. Why XLA chooses different emitters remains unresolved;
  the original historical optimized executables were not captured, so their
  precise emitter cannot be established retrospectively. No nondeterministic-
  autotuning explanation or cross-compilation bitwise guarantee is asserted.
- Diagnostic failure: a separate optional DebugOptions introspection subprocess
  exits 139. Its exact command/exit is retained, and a NumPy-only comparison
  subsequently succeeds. This is not a pytest or solver acceptance failure;
  no claim that every investigation command succeeded is made.
- Evidence: the NUM-005 bundle's `postcheck-exact-property-source.py.txt`,
  `postcheck-exact-property-red.txt`, isolated `compatibility/` files and
  `full-{cpu,cuda}.xml` preserve the discrepancy and successful test outcomes.
  `cuda-context-investigation.tar.gz` and its manifest retain the follow-up.
- Prevention: distinguish bit-matching replay of one executable for causal
  decomposition from numerical comparison across separately compiled execution
  contexts. Claim only the reproducibility actually checked, and preserve every
  observed context rather than selecting a preferred numerical value.

### API-001 — Strong-order solver metadata is not plain-JSON serializable

Discovery: 2026-11-10, additional metadata inspection during precision tests.

- Symptom: both uniform deterministic solver classes accept a strong float32
  scalar array order, but `json.dumps(result.solver_info.to_dict())` raises
  `TypeError: Object of type ArrayImpl is not JSON serializable`. The equivalent
  Python-float order exports successfully. Numerical trajectories are unaffected.
- Cause: `SolverInfo.to_dict()` uses `dataclasses.asdict` without converting
  the array stored in `fractional_order` to a JSON scalar. This qualifies the
  JSON-compatible-export expectation; numerical array-order support is not
  evidence of metadata serialization support.
- Intervention: no metadata implementation change in the weight repair.
  Record the failure separately; the selector test compares metadata identity,
  history and diagnostics without claiming successful JSON export.
- Verification: the
  [metadata observation](../validation/audits/num004-direct-precision-2026-11-10/metadata-export-observation.json)
  reproduces all four class/order-type combinations on the pre-repair source
  and repaired source. `solvers/base.py` is byte-identical across checkpoints;
  only the two strong-array cases fail in each checkpoint.
- Remaining at discovery: provide and test host-side JSON normalization without
  introducing array-to-Python conversion into numerical JIT/gradient paths. At
  that checkpoint the issue was open, not a new NUM-004 regression or a completed
  contract fix.
- Applied correction: `SolverInfo.to_dict()` now converts a non-missing concrete
  scalar order to a Python float only in its exported payload. The stored order,
  dataclass fields, diagnostic normalization and all numerical functions are
  unchanged. The method explicitly documents its host-only boundary.
- Regression evidence: two CPU tests first fail on the original `ArrayImpl`
  JSON error, then both pass after the correction. A 150-test targeted selection
  passes on CPU and CUDA, including scalar float32/float64 export through shared
  uniform/nonuniform/adaptive paths, direct/stable selectors, immutable metadata,
  independent analytic state/parameter/order gradients and lazy metadata import.
  These targeted runs precede final comment/style cleanup; their source and XML
  remain distinct from the final full-suite evidence now being collected.
- Final full suites each pass 900 tests on CPU/CUDA, one performance case
  deselected, with fresh process readbacks confirming zero exits after teardown.
  All 119 source inputs match the final capture and all enumerated test identities
  match collection and each other. Two initial full-suite launches were cancelled
  before completion to correct a stale selector-test comment; no test result is
  inferred from those runs. Their source snapshot is retained separately. The
  final capture records 119 source inputs and 900 selected tests. AST checks
  verify the original RED regression is unchanged, the selector edit is comment-
  only, and the only existing runtime change is the host export method.
- Independent source review passes without blocking findings. Its non-blocking
  suggestion to verify raw/compressed RED hashes is applied to the archive
  checker and exercised by the final host replay. Tree-specific review, later
  evidence additions and delivery are separate records, not Phase A closure.
- Boundary: this repair does not add per-state orders or whole-result JIT
  returns, and does not serialize arbitrary user-supplied diagnostic objects.
  Evidence is in the [API-001 bundle](../validation/audits/api001-metadata-export-2026-11-11/README.md).
- Prevention: test metadata export using actual supported scalar-array orders,
  not only Python configuration scalars, independently of numerical dtype tests.

## VAL-008 — Private A1 oracle forcing-ratio cancellation

- Discovery and impact: an additional pre-commit edge probe of the new private
  PL/affine-power diagnostic uses `Y=0`, `A=0`, `q=t**beta`, half order,
  `beta=1e300`, horizon one. It returns a fractional RHS of 1 instead of about
  `1e-150`. This is a new validation-helper defect caught before commit, not a
  production solver regression. Unverified arithmetic flags do not excuse a
  catastrophically wrong point diagnostic within the declared finite-power scope.
- Root cause: subtracting `gammaln(beta+1)` and `gammaln(beta+alpha+1)` loses the
  increment at large beta and produces zero, so exponentiation produces one.
  The same expression occurs in both pointwise and cell-term evaluation.
- Fix: both paths use one shared reciprocal-Pochhammer gamma-ratio helper,
  `1/poch(beta+1,alpha)`, without large log-gamma subtraction. No tolerance,
  working precision, library runtime, dependency or solver setting changes.
- Verification: nine represented-input cases (three large finite powers and
  three orders) fail before the repair. Independent log-gamma references use
  sufficient mpmath precision for the large arguments; comparisons have zero
  absolute slack so tiny nonzero coefficients cannot pass as zero. The Gamma-only
  checkpoint passes 64 focused cases per CPU/CUDA process, including both paths
  and the distinct float64 under-enclosure limitation regression.
- Evidence handling: the first two full-suite processes were explicitly killed
  to replace their numerical/test source snapshot after this discovery. They are
  cancellations, not passing or failing full suites. Their source, collection,
  static scan and original focused XML are preserved before the repair. Final
  full suites and corrected-tree implementation review are separate records in
  the [A1 trajectory bundle](../validation/audits/a1-trajectory-defect-2026-11-11/README.md).
- Remaining and prevention: ordinary reciprocal-Pochhammer evaluation is still
  not outward-rounded proof; both certification flags remain false. Check extreme
  finite arguments and tiny expected coefficients with relative tests and no
  permissive absolute floor. Prefer specialized ratios over cancellation-prone
  differences of large special-function values, and fix all sibling call paths.

## VAL-009 — Global PL hinge cancellation in the private defect diagnostic

- Discovery: the second independent code review rejects the Gamma-only tree
  `8dcbfafd1a5373088e75437551692a85fd7f7b77`, despite both full 964-test suites
  passing with zero exits and matching source/identity checks. On times
  `[0,1e-17,1]`, states `[0,1,1]`, half order and unit feedback, it reports zero
  reconstructed endpoint, history integral and defect. The endpoint must be one;
  independent 130-digit panel quadrature gives an integral about 1.128379 and
  defect about -0.128379. This is a pre-commit private-helper bug, not a solver bug.
- Root cause: large opposite global slope-jump terms lose the tiny time offset
  and cancel after rounding. Merely retaining every panel symbolically does not
  ensure its contribution survives arithmetic; finite-output guards miss this.
- Applied repair: local interpolation and positive per-panel PL basis integrals
  replace global hinges in point evaluation. Cell ranges use those same basis
  weights, retaining the active left weight's interior maximum and old-panel
  decay. A direct near-one hypergeometric prototype is rejected after a
  relative error above `2e-5`; equivalent log1p/expm1 expressions handle that
  regime. The failed design probe is preserved, not a claimed library failure.
- Verification: three graded-history regressions go RED before repair. The
  combined five new failure cases then pass within a 69-case selection; twelve
  compatibility cases bring the focused count to 81 in each CPU/CUDA process.
  Eighteen separate high-precision design checks corroborate selected basis
  formulas. Final source, suites and review are separate from the earlier
  passing-but-rejected checkpoint; all historical failures remain in the
  [trajectory bundle](../validation/audits/a1-trajectory-defect-2026-11-11/README.md).
- Limits/prevention: basis formulas and model ranges are not outward-rounded
  proofs. Check reconstruction at stored states and severe grading, compare
  independent panel quadrature, and validate special functions at both kernel
  limits before using a formally exact global expansion as a numerical oracle.
  The final review also rejects the replacement implementation for the distinct
  interpolation and active-gap cases in VAL-011; the selected repair is not a
  general numerical clearance.

## VAL-010 — Premature underflow before finite forcing scaling

- Discovery and impact: the same independent review uses half order,
  `beta=1100`, forcing coefficient `1e300`, zero candidate/feedback and target
  one half. Both point RHS and first-cell range silently return zero, although
  the true integral is representable, about `1.5690812007270112e-33`. Independent
  high-precision Gamma, integer-beta recurrence and transformed quadrature agree.
- Root cause: the time power underflows before multiplication by the large
  coefficient. Overflow/invalid/divide traps and final isfinite checks do not
  detect a finite zero that has lost the entire contribution.
- Applied guardrail: both host paths also trap intermediate underflow and raise
  explicitly. This conservatively rejects the unsafe calculation; it does not
  compute the rescued value or certify the remaining outputs. No global
  precision promotion, relaxed tolerance or approved scope deferral is implied.
- Verification: point/cell failure-path regressions both go RED, then pass with
  explicit FloatingPointError behavior. The old zero-output evidence and rejected
  review stay intact. All 81 focused cases pass per CPU/CUDA process; final
  full-suite and review evidence has its own source identity.
- Limits/prevention: a future stable scaled evaluation or verified arithmetic
  budget is still needed to accept this finite case. Test intermediate range,
  not just final finiteness, and prefer a clear unsupported-arithmetic failure
  over a plausible-looking zero used as evidence of accuracy.
  The outer trap does not cover `np.interp` internals: VAL-011 demonstrates a
  separate silent interpolation underflow in both APIs. Thus this guardrail
  covers the tested power path, not every operation in the diagnostic.

## VAL-011 — Final-cycle interpolation and active-panel arithmetic rejection

- Historical 92ff rejection checkpoint: implementation was paused after the
  then-final repair cycle. Independent review rejects immutable source tree
  `92ff3dceb217f6097bae8ccde6cf159d8daa8d14`. These are three remaining
  pre-commit private-helper defects, not regressions in the public solver. The
  helper is not an approved validation oracle; false certification flags do not
  excuse its incorrect point values or cell ranges.
- B1, local cancellation: times `[-2,-1,1e-17]`, scalar states `[0,1e20,0]`,
  zero feedback/forcing and target zero produce reconstruction/defect zero and
  last-cell range `[0,0]`. The exact represented-input PL value is approximately
  1000. `np.interp` still uses arithmetic that cancels this resolvable endpoint
  tail; replacing a global expansion by a local library primitive was insufficient.
- B2, silent internal underflow: times `[0,1e300]`, states `[0,1e-100]` and
  midpoint target `5e299` produce zero instead of the normal representable
  `5e-101` in both APIs. The internal interpolation slope is about `1e-400`.
  `np.errstate(under='raise')` catches scalar division but does not trap this
  internal `np.interp` operation; final finiteness checks also miss it.
- B3, active complement: for active panel `[-1,1e-17]`, target zero and accepted
  order `1e-20`, the fraction rounds to one. Forming `1-fraction` erases the
  independently represented gap `right-target`. The left weight is about
  `1e-20` instead of `1.001e-17`. A coupled-state probe returns component defect
  `-1.3862943611198906` instead of approximately `-1001.38629436112`, and the
  cell range excludes the reference. Protecting the old-panel complement did
  not protect this sibling active-panel conversion.
- Applied action, not a numerical fix: freeze the rejected bytes, retain all
  three failed source reviews and preserve all six independent RED cases. Do
  not initiate another repair loop, commit/push as approved, narrow the accepted
  mathematical input/order scope or claim A1 completion without an owner decision.
- Verification: all 33 indexed review files match their hash/size handles; the
  original fixture and all 125 current source inputs still match the frozen
  snapshot. Parent execution of the archived `test_independent_blockers.py`
  independently reproduces six assertion failures, no errors, actual exit one.
  It uses `PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu uv run --frozen --extra dev
  python -m pytest`, the scratch review test path, `-c pyproject.toml -q -p
  no:cacheprovider --tb=short`, and a separate parent JUnit destination. Exact
  binary-input references and original executable driver are retained in
  `final-code-review-rejected.tar.gz`; raw parent XML is preserved byte-for-byte
  in `final-blocking-parent.xml.gz`, with hashes in
  `final-review-preservation.json` in the
  [trajectory audit bundle](../validation/audits/a1-trajectory-defect-2026-11-11/README.md).
- Test boundary: the existing 81 focused CPU tests pass in the reviewer process;
  selected 90 panel-weight comparisons also pass. The default CPU full suite
  passes 981 cases with one performance deselection, actual exit zero and exact
  source/identity checks. These default tests do not contain the six additional
  independent RED assertions and do not override the rejection. At the rejection
  checkpoint, completion of the current CUDA full suite was not yet verified.
- Subsequent historical 92ff completion readback: both CPU/CUDA full processes
  exit zero
  with 981 passing cases and one performance deselection each. Both XML identity
  sets match the frozen collection; all 125 declared source inputs are unchanged.
  `rejected-checkpoint-results.json` and `pre-arithmetic-checkpoint.tar.gz` members
  `cpu-readback.json`, `cuda-readback.json` and `executions.json` retain this
  completed evidence for the rejected source. The mutable root filenames are
  now current-candidate completion targets, not historical references. This
  evidence neither supersedes the six independent RED failures nor authorizes
  another implementation cycle, commit/push, scope deferral or A1 acceptance.
- Remaining/prevention: review the arithmetic/input-domain contract before more
  implementation. Audit library primitives as well as explicit scalar formulas,
  and compute/check sibling gap and scaling paths independently. No tolerances,
  global precision, core runtime, dependencies or public API were changed. Working
  arithmetic verification, total numerical certification and A1 acceptance remain
  false; no scope deferral or phase boundary change is implied by the pause.

- Owner-authorized next step, 2026-11-11: "okay, agreed. proceed with your
  recommendation." This approves the proposed arithmetic-contract review followed
  by one new bounded repair/review cycle, not the existing rejected bytes. The
  [contract](../validation/audits/a1-trajectory-defect-2026-11-11/arithmetic-contract.md)
  passed independent technical review before numerical implementation. Its exact
  reviewed draft and six hash-verified evidence files are archived separately;
  technical clearance is not source approval. Canonical failures must recover
  their reference values, while
  genuinely unsafe intermediate arithmetic must fail explicitly. No tolerance
  relaxation, global precision promotion, mathematical-domain exclusion or
  history truncation is authorized. `pre-arithmetic-checkpoint.tar.gz` and its
  layout preserve the previous mutable evidence and original 54-file manifest.
  A further blocking final-source review must again stop for an owner decision.

- Expanded regression evidence: the independently designed 36-case matrix has
  13 actual RED failures and 23 passes on the pinned rejected source, exit one.
  The failures comprise six canonical and four signed-state inaccurate-return
  cases, plus three masked intermediate-underflow policy failures. The latter
  do not demonstrate gross final-value error: a dominant retained term can hide
  a tiny product while leaving the rounded final value unchanged. The compact
  `arithmetic-test-design.tar.gz` also preserves its earlier scratch test-design
  run without combining counts or treating an overly strict failure control as
  a scientific accuracy defect.
- Default-suite port: `tests/unit/test_volterra_arithmetic.py` preserves all
  reference/test logic, inputs and tolerances, with only the current-module
  loader, formatting, a local variable rename and dispatch typing adapted.
  AST comparison verifies those declared non-numerical adaptations. Parent RED
  independently reproduces 36 tests / 13 failures / no errors, actual exit one;
  exact pre/post bytes for 126 inputs match. Raw XML, source, observations and
  the port record are retained in `arithmetic-regression-red.tar.gz` and its
  index. At that RED checkpoint, the fresh implementation context was applying
  the approved shared repair; GREEN, source approval and full suites were still
  pending. Subsequent results are separate steps below, not changes to the RED.

- Implementation GREEN checkpoint, before source approval: a fresh context
  changes only the benchmark
  helper. Shared checked float64 primitive operations replace opaque interpolation
  and contractions; both endpoint distances and the active-panel right gap are
  independent, stored-knot identity is exact, and products are checked before
  fixed-order accumulation. All 117 focused cases pass in parent CPU/CUDA-
  configured processes, actual exits zero; only the helper differs from RED.
  All 126 source inputs match the frozen four-file reference
  `bf3d4fa06026f4f2efedcf9d899c75ebca53cdbd`. This is GREEN evidence, not approval.
- Pre-review parent probe, classification then pending: constant represented states
  `[1e20,1,-1e20]` with a feedback row of ones produce zero point defect/cell
  range versus an exact-input component defect about `-1.1283791670955126` at
  time one, half order. This is fixed-order cancellation, not underflow, and is
  outside the 117-case focused selection. The final reviewer has the exact raw
  probe and must adjudicate the contract's conditioning limits versus a blocking
  point-diagnostic failure without using false certification flags as an excuse.
  No further numerical changes occurred during that one final review. At that
  stage current-source full suites were deliberately deferred until its verdict,
  to avoid spending resources on another potentially rejected source. Prior 981-case successes
  remain historical evidence for the rejected 92ff checkpoint only.

- Final scoped source review: `bf3d4fa06026f4f2efedcf9d899c75ebca53cdbd` passes
  with empty security/logic-error lists. All six canonical recoveries independently
  succeed; 117 focused CPU cases and additional mathematical/range probes pass
  or reject unsafe intermediates as required. All 38 indexed review files,
  four pinned sources, 126 archive inputs and the fixture match their handles.
  The parent cancellation probe is explicitly classified as SCI-003, not ignored
  or repaired by this cycle. Current CPU/CUDA full suites subsequently completed
  with 1,017 passes, one deselection and confirmed exit zero each. Exact selected
  XML identities and all 126 input hashes match. The separate VAL-012 artifact-
  linkage correction is implemented and exercised; corrected independent artifact
  review passes separately;
  no scientific acceptance or numerical certificate is implied.

## SCI-003 — Cancellation-dominated private diagnostic values

- Status/impact: open research/arithmetic limitation. A constant represented
  trajectory `[1e20,1,-1e20]`, feedback row `[1,1,1]`, half order and time one
  returns zero component defect and cell range `[0,0]`, versus exact-input
  defect about `-1.1283791670955126`. These are substantive false-zero values,
  not evidence of exact zeros or a small scientific residual.
- Evidence-backed cause: checked products are finite and no underflow occurs.
  Fixed-order addition loses the unit term between opposite `1e20` contributions.
  The exact feedback is one; the absolute product sum is
  `200000000000000000001`, condition number about `2e20`, and its product with
  binary64 unit roundoff about 22,204.46. The unit loss is about `5e-21` of that
  absolute sum and consistent with ordinary floating addition. Reordering the
  unchanged components restores the term. Range guards do not control this error.
- Review distinction: the independent reviewer classifies this as nonblocking
  only for the owner-approved contract, which explicitly permits checked fixed-
  order additions and excludes conditioning/summation/global relative-accuracy
  bounds. That does not endorse the inaccurate value, use false certification
  flags as an excuse, narrow the mathematical domain or close A1. A source pass
  is not scientific residual acceptance.
- Applied action: preserve the exact binary inputs, output, high-precision
  reference, condition calculation and permutation controls in the final source
  review archive. Disclose the limitation in the audit/programme/changelog. No
  cancellation-robust numerical redesign is applied in this bounded cycle.
- Verification: parent independently reproduced the false zero; the final
  reviewer reproduced and quantified it while all 117 focused cases passed.
  `arithmetic-code-review.tar.gz` retains `conditioning-probe.json`, executable
  checks and raw results. This probe is not one of the 117 focused tests and
  must not disappear behind their passing count.
- Remaining/prevention: require independent conditioning and evaluation-error
  control before treating these outputs as a scientific acceptance oracle.
  Distinguish computed zero coefficients from exact algebraic zeros, intermediate
  range safety from cancellation accuracy, and ordinary floating model ranges
  from certified enclosures. A cancellation-robust redesign requires separate
  authorization; all arithmetic/certification flags and A1 acceptance stay false.

## VAL-012 — Delivery documentation and completion-readback linkage

- Status/impact: resolved at the artifact-integrity gate. The initial artifact
  audit failed independently of the scoped source pass; its delivery block was
  retained until corrected checks and independent re-review passed. This is not
  scientific acceptance. The reviewed numerical source, its 126 inputs and
  1,017 selected tests are not
  changed by this issue. No numerical repair or source-approval cycle is reopened.
- Symptoms: DOC-01 found an old paragraph calling rejected `92ff...` the current
  source. EVID-01 found that finalization could accept a readback with an incorrect
  `xml_sha256` and zero `source_inputs_verified`; the verifier did not inspect
  current backend readbacks. Regenerating checksums would preserve those fields
  without validating their meaning.
- Evidence-backed causes: chronological documentation retained an unqualified
  current-tense label after a later source freeze. Completion checks validated
  selected counters/flags independently but omitted their cross-record binding
  to raw XML, the complete source snapshot and the originating process plan.
  The audit executed the existing readback predicates against deliberately bad
  synthetic metadata and observed acceptance. This is controlled integrity-test
  evidence, not a fabricated candidate run or a candidate numerical failure.
- Preservation: all 41 indexed audit proof files, the ten frozen review inputs
  and original pre-fix CPU readback are hash/size checked and archived in
  `document-integrity-audit-failed.tar.gz`; the preservation index retains the
  original failed verdict. The historical 54-file numerical manifest is separate
  and unchanged.
- Applied documentation fix: label 92ff explicitly as the rejected historical
  panel-repair checkpoint; cite historical 981-case readbacks inside
  `pre-arithmetic-checkpoint.tar.gz` rather than mutable root targets. Mark
  earlier pending steps as chronological checkpoints instead of current status.
- Evidence fix: both completion CLIs use the same standard-library validator for
  XML digest/counts/exact identities, every source-input hash/count, reviewed tree,
  canonical types and backend/session/PID/exit-path observations. Actual local
  exit bytes are preserved and hashed. Artifact-only replay checks the preserved
  bytes; current-source mode additionally checks actual local inputs/exit files.
  A parent portability RED exposed a remaining unshipped scratch-producer
  dependency in the controlled tests; the byte-identical capture CLI is now
  included in the audit and selected through a repository-relative path.
- Verification: initial strict pre-fix controls have four failures/two passes,
  exit one. Expanded original-script replay has 101 failures/23 passes, exit one;
  corrected scripts have 124 passes/exit zero and catch all 19 guard-removal
  mutants. Parent portability RED fails once as expected, then all 125 controlled
  metadata/portability tests pass. These synthetic controls are not candidate
  numerical outcomes. The early no-op XML mutation and corrected replay are
  preserved honestly, not counted as an implementation regression. All 49 indexed
  implementation files and 19 raw mutation XML files are verified in the 87-entry
  `completion-integrity-repair.tar.gz` archive/index. Fresh actual CPU/CUDA
  readbacks pass the new capture checks, retaining 1,017 exact selected identities
  per backend, all 126 inputs and actual zero exits. Both verifier modes pass,
  including isolated portable replay without local source files. Corrected
  independent artifact review passes with empty security/logic lists, 125 passing
  controls and 43 additional copied-record CLI controls. Its 313 indexed proof
  files and the exact original 85-file manifest are hash/size checked and retained
  in `corrected-artifact-review.tar.gz` and the preservation record. Status-only
  clarifications/new review artifacts/fresh delivery records are separately bound
  after that frozen review; no numerical helper, test, contract or acceptance
  criterion changes. Passing numerical suites alone did not supply this clearance.
- Remaining/prevention: validate the relationships represented by metadata before
  checksumming it, including canonical types and exact process/source identities.
  Require actual process completion, not a printed pytest summary. Preserve failed
  audits and synthetic-control labels; record integrity, scientific acceptance
  and numerical source approval remain separate gates. SCI-003 and all negative
  certification/A1 flags remain unchanged.

## OP-F01 — Uniform Caputo L1 weight cancellation and reciprocal gamma stability

Discovery: 2026-12-08, numerical-core audit across `hp.ops` and `hp.solvers`.

- Affected files: `src/hpfracc/ops/fractional.py`, `src/hpfracc/ops/kernels.py`,
  `tests/unit/test_ops_defect_fixes.py`.
- Pre-fix symptoms and impact: in `float32`, uniform Caputo `_l1_weights`
  suffered catastrophic subtractive cancellation at large lag $k$ and as
  $\alpha \to 1^-$; against 60-digit `mpmath` at $N=4096, k=4095$, relative
  errors were `2.920464e-4` ($\alpha=0.05$) and `1.465146e-3` ($\alpha=0.95$).
  Additionally, uniform `caputo` and nonuniform `_caputo_nonuniform_op`
  evaluated `1.0 / jax.scipy.special.gamma(2.0 - alpha)` (relative error
  `7.703413e-7` in `float32` at $\alpha=0.05$) instead of the repository's
  cancellation-safe `_rgamma1p(1.0 - alpha)`.
- Evidence-backed root cause: `_l1_weights` in `fractional.py` and `kernels.py`
  evaluated `(ks + 1.0) ** (1.0 - alpha) - ks ** (1.0 - alpha)` directly,
  losing significant digits as $k$ grew, while `caputo` and
  `_caputo_nonuniform_op` bypassed `_rgamma1p` in `hpfracc.ops._special`.
- Applied fix:
  - Rewrote `_l1_weights(alpha, n)` in both `src/hpfracc/ops/fractional.py` and
    `src/hpfracc/ops/kernels.py` to return exact `1.0` at $k=0$ and
    `k**(1 - alpha) * expm1((1 - alpha) * log1p(1 / k))` for $k \ge 1$ in the
    working weight dtype, avoiding both subtractive cancellation and `0 ** exp`
    NaN cotangents while preserving the 2-positional-argument signature.
  - Updated uniform `caputo` and nonuniform `_caputo_nonuniform_op` in
    `src/hpfracc/ops/fractional.py` to normalize via `_rgamma1p(1.0 - alpha)`
    in `weight_dtype`.
- Verification (CPU, local locked environment):
  - `JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1` runs of
    `uv run --frozen python -m pytest tests/unit/test_ops_defect_fixes.py tests/unit/test_solver_defect_fixes.py -q`
    both passed (`167 passed` in each mode), covering `_l1_weights` vs
    60-digit `mpmath`, `_rgamma1p` normalization for scalar, per-state vector,
    and nonuniform `caputo`, and `jit`/`grad`/`jvp`/`vjp` finite-difference
    checks at `n=1` and `n>=2`.
  - Independent probe script `verify_followup_probes.py` (`JAX_ENABLE_X64=0`,
    `float32`): at $N=4096, k=4095$, `_l1_weights` relative error fell to
    `9.495462e-8` ($\alpha=0.05$, worst sampled `2.054671e-7` at $k=1000$) and
    `1.076326e-7` ($\alpha=0.95$, worst sampled `1.617451e-7` at $k=1000$);
    `1.0 / _rgamma1p(1.0 - alpha)` relative error was `2.042885e-8`
    ($\alpha=0.05$) and `1.489878e-8` ($\alpha=0.95$).
  - `verify_followup_probes.py` (`JAX_ENABLE_X64=1`, `float64`): at $k=4095$,
    `_l1_weights` relative error was `2.311056e-16` ($\alpha=0.05$) and
    `1.477214e-15` ($\alpha=0.95$); `1.0 / _rgamma1p(1.0 - alpha)` relative
    error was `1.392265e-17` ($\alpha=0.05$) and `4.437820e-17` ($\alpha=0.95$).
  - `verify_ops.py` (`JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1`): `grad_alpha`
    and `grad_vector_order` remained finite and consistent with finite
    differences across `full`, `fft`, `short_memory`, `soe`, and nonuniform
    `caputo`, with `caputo_singleton_n1_grad_alpha == 0.0`.
- Remaining limits: working-precision (`float32` vs `float64`) still limits
  final accuracy when `1.0 - alpha` rounds in `float32` near $\alpha \to 1^-$;
  legacy SOE fitting (`soe_fit="legacy"`) retains documented poor conditioning
  on long horizons (e.g., `N=4096` `legacy_cond_AtA ~ 4.92e4` and
  `legacy_signal_rel_l2_err ~ 0.970` in `verify_followup_probes.py`); remote CI
  and CUDA verification are separate from these local CPU runs.
- Prevention: prefer cancellation-free `expm1`/`log1p` formulations for adjacent
  fractional powers and reuse `_rgamma1p` consistently across all operator and
  solver normalizations rather than calling `gamma(2 - alpha)`.

## OP-F02 — Dtype promotion of float32 inputs under `JAX_ENABLE_X64=1`

Discovery: 2026-12-08, numerical-core audit across `hp.ops`.

- Affected files: `src/hpfracc/ops/fractional.py`, `src/hpfracc/ops/kernels.py`,
  `tests/unit/test_ops_defect_fixes.py`.
- Pre-fix symptoms and impact: when `JAX_ENABLE_X64=1` was active, `float32`
  signals with `float32` (or Python `float`) orders silently promoted to
  `float64` in `caputo` at `n=8` and in `grunwald_letnikov` /
  `riemann_liouville` at both `n=1` and `n=8` across `full`, `fft`,
  `short_memory`, and `soe` with `soe_fit="legacy"`, while `caputo` at `n=1`
  and `soe_fit="scaled_tail"` stayed `float32`. This caused inconsistent output
  dtypes across operator length and history policies.
- Evidence-backed root cause: untyped `jnp.arange`, `jnp.ones`, `jnp.zeros`,
  `jnp.linspace`, `jnp.eye`, and `jnp.where(..., 0.0)` calls defaulted to
  `jnp.result_type(float)` (`float64` when x64 is enabled), and weak/scalar
  orders were not cast to `weight_dtype = jnp.result_type(values.real.dtype,
  alpha, float)` before constructing weights, FFT padding, or SOE bases.
- Applied fix:
  - Derived `weight_dtype = jnp.result_type(values.real.dtype, alpha_w, float)`
    in `grunwald_letnikov` and `caputo` (and consistent `out_dtype` at
    `n_time == 1`) in `src/hpfracc/ops/fractional.py`, passing typed orders and
    `dt_typed` through weight construction, SOE fitting, and scaling.
  - Typed `_gl_weights`, `_l1_weights`, `_lower_triangular_history_matrix`,
    `_fft_history_convolution` zero-padding, `_soe_components`, `_soe_weights`,
    and `_least_squares_solve` in `src/hpfracc/ops/fractional.py` and
    `src/hpfracc/ops/kernels.py` against `weight_dtype` / operand dtypes.
- Verification (CPU, local locked environment):
  - `test_op_f02_float32_and_complex64_dtype_preservation` and
    `test_op_f02_float64_preserved_under_x64` in
    `tests/unit/test_ops_defect_fixes.py` pass under both `JAX_ENABLE_X64=0`
    and `JAX_ENABLE_X64=1` (`167 passed` combined with solver defect tests),
    verifying eager and `jax.jit` outputs across `n=1` and `n=8`, `float32`,
    `complex64`, and `float64` signals, nonuniform `caputo`, and all five
    history configurations.
  - `verify_followup_probes.py` (`JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1`):
    all 30 `(operator, n in {1, 8}, history)` probes for `float32` signal and
    order return exact `float32`.
- Remaining limits: integer signals paired with weak Python `float` orders
  still follow JAX's default floating dtype (`float64` when x64 is enabled,
  `float32` when disabled); experimental `hp.prob` dtype behavior (e.g.,
  `C-FND-04_fsde_f32_y0` promoting under `x64=1` in `verify_followup_probes.py`)
  is outside this core-operator fix.
- Prevention: compute explicit working dtypes from array operands before
  allocating index ranges, padding, or identity matrices, and test all `n=1`
  and `n>=2` paths under `JAX_ENABLE_X64=1`.

## OP-F03 / SOL-02 — Order, step-size, and time-node validation

Discovery: 2026-12-08, numerical-core audit across `hp.ops` and `hp.solvers`.

- Affected files: `src/hpfracc/ops/orders.py`, `src/hpfracc/ops/fractional.py`,
  `tests/unit/test_ops_defect_fixes.py`, `tests/unit/test_solver_defect_fixes.py`.
- Pre-fix symptoms and impact:
  - `as_order` accepted Python `complex` (raising `TypeError` inside NumPy 2.x
    `np.asarray(..., dtype=float)` and falling into the JAX tracer deferral
    branch), coerced complex NumPy/JAX arrays with `ComplexWarning` while
    discarding imaginary parts, and accepted empty arrays (`[]`,
    `jnp.array([])`), booleans, and numeric strings. Calling
    `PredictorCorrector(dt=0.1, order=0.5 + 0.1j)` silently ran with
    `ComplexWarning` and scatter truncation `FutureWarning`, returning a
    complex trajectory (`SOL-02`).
  - `_validate_dt` omitted `isfinite`, allowing `dt=float("inf")` to pass
    `caputo(..., dt=float("inf"))`.
  - `_validate_time_nodes` omitted real-dtype checks, allowing complex time
    nodes `t = jnp.array([0.0, 1.0]) + 0.1j` to pass lexicographic NumPy
    comparisons.
- Evidence-backed root cause: `as_order` attempted `np.asarray(alpha,
  dtype=float)` inside a broad `except (TypeError, ValueError)` tracer fallback
  without checking Python scalar types, `.dtype`/`.shape` metadata, or empty
  `size == 0`, while `_validate_dt` and `_validate_time_nodes` checked ordering
  or positivity without finiteness/real-numeric dtype guards.
- Applied fix:
  - Hardened `as_order` and `validate_order` in `src/hpfracc/ops/orders.py` to
    reject `None`, `bool`, `complex`, `str`, `bytes`, complex/boolean/non-numeric
    dtypes (including on JAX tracers via `.dtype`), and zero-size shapes/arrays
    with `ValueError` and zero warnings, checking `_is_tracer_conversion_error`
    via `sys.modules.get("jax")` so JAX is still never imported eagerly.
  - Hardened `_validate_dt` (`isfinite` plus type/dtype rejection) and
    `_validate_time_nodes` (static real-numeric dtype check and narrowed
    tracer conversion catch) in `src/hpfracc/ops/fractional.py`.
- Verification (CPU, local locked environment):
  - `tests/unit/test_ops_defect_fixes.py` and
    `tests/unit/test_solver_defect_fixes.py` (`167 passed` under both
    `JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1`) verify `ValueError` rejection
    with zero `ComplexWarning` and zero scatter `FutureWarning` across eager
    and JIT-traced invalid orders, invalid `dt`, complex/bool `t`, solver
    construction with complex/empty orders (`SOL-02`), and lazy-JAX import
    preservation via a `NoJax` subprocess check.
  - `verify_followup_probes.py` (`JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1`):
    `as_order(0.5 + 0.1j)`, `as_order(jnp.array([]))`, `_validate_dt(inf)`,
    `caputo(..., dt=inf)`, `caputo(..., t=complex)`, and
    `PredictorCorrector(dt=0.1, order=0.5+0.1j)` all fail cleanly with
    `ValueError`.
- Remaining limits: value-range checks on traced real scalar/vector orders
  (`0 < alpha < 1`), traced `dt`, and traced real time nodes inside `jax.jit`
  remain deferred at trace time (`verify_ops.py` continues to record
  `jit_invalid_order_1.5.accepted_silently = true`), matching the documented
  JIT boundary in `docs/validation/capabilities.md`; non-causal dense/FFT
  `0 * NaN` propagation (`caputo_nan_before_idx5_finite = false`) remains
  standard IEEE-754 arithmetic.
- Prevention: inspect static type, `.dtype`, and `.shape` before array coercion,
  avoid `np.asarray(..., dtype=float)` in validation helpers, and restrict
  tracer deferral strictly to `TracerArrayConversionError`.

## OP-F04 — Complex signal support in uniform FFT history convolution

Discovery: 2026-12-08, numerical-core audit across `hp.ops`.

- Affected files: `src/hpfracc/ops/kernels.py`, `docs/api/contract.md`,
  `docs/validation/capabilities.md`, `tests/unit/test_ops_defect_fixes.py`.
- Pre-fix symptoms and impact: `hp.ops.caputo`, `grunwald_letnikov`, and
  `riemann_liouville` with `history="fft"` crashed on `complex64` and
  `complex128` inputs with `ValueError: only real valued inputs supported for
  rfft`, while `full`, `short_memory`, `soe`, and nonuniform `caputo` all
  supported complex signals.
- Evidence-backed root cause: `_fft_history_convolution` in
  `src/hpfracc/ops/kernels.py` unconditionally called `jnp.fft.rfft` and
  `jnp.fft.irfft` without checking `jnp.iscomplexobj`.
- Applied fix: updated `_fft_history_convolution` in `src/hpfracc/ops/kernels.py`
  to dispatch to `jnp.fft.fft` / `jnp.fft.ifft` when either `values_2d` or
  `weights` is complex while keeping the `rfft` / `irfft` fast path for real
  operands, with typed zero-padding matching operand dtypes. Updated
  `docs/api/contract.md` and `docs/validation/capabilities.md` to reflect real
  and complex uniform-grid FFT support.
- Verification (CPU, local locked environment):
  - `test_op_f04_fft_complex_signals_and_gradients` in
    `tests/unit/test_ops_defect_fixes.py` (`167 passed` under both
    `JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1`) passes for `caputo`,
    `grunwald_letnikov`, and `riemann_liouville` across `complex64`/`complex128`,
    1-D and multi-feature signals, `n in {1, 16, 17}`, scalar and per-state
    orders, matching `history="full"` and `op(Re(x)) + 1j * op(Im(x))`, and
    matching `jax.jit(jax.grad(...))` w.r.t. order and input.
  - `verify_ops.py` (`JAX_ENABLE_X64=0`): `complex_signal_caputo.fft` returns
    `complex64` with `vs_real_imag_parts_err = 3.9984013255889295e-07`
    (comparable to `full` at `4.339283634635649e-07`).
  - `verify_ops.py` (`JAX_ENABLE_X64=1`): `complex_signal_caputo.fft` returns
    `complex128` with `vs_real_imag_parts_err = 6.280369834735101e-16`
    (comparable to `full` at `9.155133597044475e-16`).
- Remaining limits: complex FFT execution uses full complex transforms rather
  than half-spectrum `rfft`/`irfft` (roughly 2x FFT buffer/work), assumes real
  fractional orders in `(0, 1)`, and checked cases do not establish arbitrary-
  shape or long-horizon coverage beyond the tested matrices.
- Prevention: test all declared history policies (`full`, `fft`,
  `short_memory`, `soe`) against the same real and complex input dtype matrix.

## SOL-01 — Scalar-order guard in deterministic solvers

Discovery: 2026-12-08, numerical-core audit across `hp.solvers`.

- Affected files: `src/hpfracc/solvers/predictor_corrector.py`,
  `tests/unit/test_solver_defect_fixes.py`.
- Pre-fix symptoms and impact: `v0.1_engineering_contract.md` §5.2 restricts
  deterministic solvers to scalar fractional orders (`alpha.ndim == 0`), yet
  `PredictorCorrector`, `ImplicitPredictorCorrector`,
  `NonUniformPredictorCorrector`, and `AdaptivePredictorCorrector` accepted
  non-scalar array/list orders (e.g., `jnp.array([0.4, 0.6])`). On mismatched
  shapes they failed late inside JAX broadcasting (`ValueError` / `TypeError`),
  and when `len(order) == n_time == len(y0)` they executed with silent
  time/state broadcasting corruption before failing `SolverInfo.to_dict()`.
- Evidence-backed root cause: `_stable_pece_weights` and
  `AdaptiveForcingQuadrature` enforced `ndim == 0`, but
  `src/hpfracc/solvers/predictor_corrector.py` called bare `as_order` in
  dataclass `__post_init__` and execution entry points without checking
  `ndim == 0`, and `_pece_weights` lacked a scalar guard.
- Applied fix: added `_validate_scalar_order(order)` (validating via `as_order`
  and raising `NotImplementedError` when `ndim != 0` without eagerly importing
  JAX for Python scalars) and enforced it in `__post_init__` of all four
  deterministic solver classes, in `_setup`, `_simulate_nonuniform`,
  `_simulate_adaptive`, and inside `_pece_weights`.
- Verification (CPU, local locked environment):
  - `tests/unit/test_solver_defect_fixes.py` (`167 passed` combined with ops
    defect tests under both `JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1`) confirms
    `NotImplementedError` before model evaluation across all four solvers
    (including `direct`/`stable`, `step_doubling`/`subdivision`, the
    `len(order) == n_time == len(y0) == 2` silent-corruption edge case,
    `jax.jit`-traced vector orders, and `_pece_weights`), while preserving
    no-JAX import on scalar solver construction.
  - `verify_followup_probes.py` (`JAX_ENABLE_X64=0` and `JAX_ENABLE_X64=1`):
    all four deterministic solvers raise `NotImplementedError: Deterministic
    solvers support only a scalar fractional order in v0.1; got order with
    ndim=1.` on `order=jnp.array([0.4, 0.6])`.
- Remaining limits: per-state vector orders remain unimplemented in v0.1
  deterministic solvers; value checks on traced scalar orders under `jax.jit`
  remain deferred until execution/eager inspection.
- Prevention: enforce structural contract preconditions (`ndim == 0`) at both
  configuration `__post_init__` and execution entry points, matching sibling
  guards across the solver module.

## OP-F05 / OP-F07 / OP-F08 — Operator diagnostics, cleanup, and edge fixes

Discovery: 2026-12-08 audit; resolved cleanly in post-`24f548f` hardening.

- Affected files: `src/hpfracc/ops/__init__.py`, `src/hpfracc/ops/analytic.py`,
  `src/hpfracc/ops/_special.py`, `src/hpfracc/ops/kernels.py`,
  `src/hpfracc/ops/fractional.py`, `src/hpfracc/ops/base.py`.
- Root causes and fixes:
  - `OP-F05`: `OperatorInfo.method` reported `"l1_full_history"` /
    `"full_history_convolution"` for `short_memory` and `soe` and leaked unused
    diagnostic keys. Added `_history_method_label` and method-scoped
    diagnostics.
  - `OP-F07`: Removed duplicated weight/matrix definitions in `kernels.py`,
    removed dead dense `_soe_convolution`, and removed private aliases from
    `hp.ops`.
  - `OP-F08a`: `analytic.py` used `math.gamma(power + 1.0)`, overflowing for
    `power >= 171.0`; replaced with `exp(lgamma(...) - lgamma(...))`.
  - `OP-F08b`: `caputo` at `n_time == 1` returned integer zero arrays and masked
    `NaN`; replaced with floating/promoted `0.0 * values` preserving `NaN`.
  - `OP-F08c`: `window_steps` accepted `bool`/floats silently; now rejects
    `bool` and non-`Integral` inputs with `ValueError` while intentionally
    preserving `max(1, int(window_steps))` clamping for integers `<= 0` per the
    documented `docs/validation/windowed-history.md` compatibility contract and
    `tests/unit/test_windowed_history.py`.
  - `OP-F08d`: Updated the `1 - gamma` constant in `_special._rgamma1p` to the
    nearest float64 value `0.42278433509846714`.
  - `OP-F08e` (documented behavior): Dense `full` and `fft` convolution retain
    IEEE-754 `0.0 * NaN = NaN` non-causal propagation across earlier indices.
- Verification (CPU): `tests/unit/test_experimental_and_minor_fixes.py`,
  `tests/unit/test_windowed_history.py` (`0, 1, 5, 100`), `JAX_ENABLE_X64=0` and
  `JAX_ENABLE_X64=1` targeted sweeps pass.

## SOL-03 / SOL-04 / SOL-05 / SOL-06 / SOL-07 — Solver validation, parity, and split

Discovery: 2026-12-08 audit; resolved in `src/hpfracc/solvers/`.

- Affected files: `src/hpfracc/_backend.py`,
  `src/hpfracc/solvers/_{validation,uniform,nonuniform,adaptive}.py`,
  `src/hpfracc/solvers/predictor_corrector.py`,
  `src/hpfracc/solvers/bounded_forcing.py`, `src/hpfracc/solvers/base.py`.
- Root causes and fixes:
  - `SOL-03`: `_inputs_at` only slices leading time axis when
    `n_time > 1 and value.ndim > 0 and value.shape[0] == n_time`, and
    `_adaptive.py` passes static `inputs` directly.
  - `SOL-04`: `BoundedForcing` switched from `jnp.tensordot` to `_history_dot`.
  - `SOL-05`: `NonUniformPredictorCorrector` / adaptive weights replaced
    `1.0 / gamma(alpha)` with `alpha * _rgamma1p(alpha)`.
  - `SOL-06`: Rejected `bool`/non-integral `newton_iterations` & `max_steps`,
    added `initial=0.0` in `jnp.max` for empty `y0` in
    `ImplicitPredictorCorrector`, rejected `bool` time grids, and promoted
    `history_dtype = jnp.result_type(y0.dtype, f0.dtype, float)` in `_setup` /
    `_simulate_nonuniform`.
  - `SOL-07` & Priority 2 decomposition: Decomposed monolithic
    `predictor_corrector.py` into internal `_validation`, `_uniform`,
    `_nonuniform`, and `_adaptive` modules while keeping `predictor_corrector`
    as a compatible facade with dynamic dispatchers honoring legacy monkeypatches
    on `pc._pece_weights` / `pc._nonuniform_pece_weights`.
- Remaining note on `JAX_ENABLE_X64=1`: In pre-existing
  `tests/unit/test_uniform_weights.py::test_float32_residuals_against_frozen_legacy_arithmetic`,
  the test creates untyped `initial_state=jnp.ones(1)` which becomes `float64`
  under global `JAX_ENABLE_X64=1` and erases the `float32` legacy cancellation
  it checks (`512/513` pass with `X64=1`; `513/513` pass under standard
  `JAX_ENABLE_X64=0`).

## C-FND-01..10 — Experimental (`hp.prob`, `hp.nn`) and benchmark hardening

Discovery: 2026-12-08 audit; resolved in `src/hpfracc/{prob,nn}/` and
`benchmarks/numerical/`.

- `C-FND-01`: `weighted_quantile` uses working-dtype tolerance, normalized
  `cumulative / last_cum`, and `.at[-1].set(True)` so `q=0/1` in `float32` and
  trailing zero weights never overflow or select zero-weight tail entries.
- `C-FND-02`: `posterior_predictive` normalizes positive weights directly and
  rejects negative, all-zero, or non-finite weights.
- `C-FND-03 / 04 / 05 / 08`: `simulate_stochastic` enforces
  `isinstance(solver, PredictorCorrector)` (`TypeError`), computes kernels
  via `_rgamma1p` / `_pece_weights` / `_history_dot` / `expm1`/`log1p`, passes
  `dtype=real_dtype` to `jax.random.normal` (`float32` preserved even with x64),
  checks `alpha > 0.5` tracer-safely for `alpha` gradients, and records
  `diagnostics["weight_evaluation"] = "direct"` plus shared-increment
  `O(h^(2*alpha-1))` variance-bias warnings.
- `C-FND-06 / 07 / 09`: `NeuralFODE.solver` widens to all five deterministic
  solvers; `mse_loss` enforces matching shapes; `trajectory_mse` rejects adaptive
  grids; `gaussian_log_likelihood` enforces shapes and differentiates through
  `noise_scale`; `CalibrationResult`, `PosteriorPredictiveResult`,
  `OperatorInfo.to_dict()`, and `SolverInfo.to_dict()` export `Provenance` and
  JSON-clean Python floats.
- `C-FND-10`: `solver_validation/report.py` replaces `/ gamma(...)` with
  `* exp(-lgamma(...))`, and `gradient_checks.py` enforces x64 for float64
  finite-difference gradient checks.

## Phase A2 / A3 — SOE selection, memory scaling, and coverage gates

- Added `hp.ops.select_soe_poles`, `SOECandidateResult`, `SOESelectionResult`,
  and `soe_tol` / `soe_pole_candidates` (`ops/_soe.py`, `ops/fractional.py`)
  running candidate evaluation under `jax.ensure_compile_time_eval()` without
  monotonicity assumptions or silent dense fallback.
- Observed empirical accuracy floor: on `scaled_tail` with fixed 400
  projected-gradient iterations at `alpha=0.3, n_samples=256`, candidate error
  is non-monotonic and reaches a `~1.66e-3` (`l1`) / `~1.82e-3` (`gl`) floor at
  8 poles, preventing `5e-4` from succeeding at `alpha=0.3` until optimizer
  iteration/pole scheduling is improved in future work.
- Added isolated-worker `benchmarks/numerical/memory_scaling.py --check` (`full`,
  `fft`, `short_memory`, `scaled_tail` SOE across `n=256..2048` forward/reverse
  on CPU) and `tests/unit/test_phase_a_coverage.py` (A1/A2/A3 gates). CUDA
  hardware measurements remain deferred to a CUDA environment.

## NUM-006 — Remaining bare `@` SOE contractions (`precision="highest"`)

Discovery: 2026-12-09, GPU contraction audit on NVIDIA GeForce RTX 5070 Laptop
GPU (CUDA 13, `jax 0.10.1`).

- Symptom and benchmark measurement: on RTX 5070 with default JAX matmul
  precision (`None`, allowing TF32), a `32x32 @ 32x256` `float32` matrix
  product showed `7.880e-3` max error vs `float64` host reference compared to
  `4.822e-6` with `precision="highest"`. Five contractions in `ops/_soe.py`
  (`_fit_scaled_tail`, `_apply_soe`, `_kernel_errors`) and `ops/kernels.py`
  (`_soe_weights`) still used bare `@` rather than `precision="highest"`.
- Applied fix: converted all five contractions to explicit
  `jnp.matmul(..., precision="highest")` (and verified zero `ast.MatMult` nodes
  remain across `src/hpfracc/`).
- Verification: `tests/unit/test_gpu_and_parallel_features.py` verifies `float32`
  `_soe_weights`, `_fit_soe`, `_apply_soe`, and `_kernel_errors` against host
  `float64` references within `2e-5` on both CPU and RTX 5070.

## GPU-001 — Accelerator SOE parallel scan, `vmap` workflows, and VRAM scaling

Discovery: 2026-12-09, RTX 5070 CUDA 13 profiling on the Phase A tree.

- Symptoms & causes:
  1. Sequential length-`N` `jax.lax.scan` in `_apply_soe` ran **16–60x slower**
     on RTX 5070 (`10.400 ms` at `n=2048, f=4`, `40.754 ms` at `n=8192, f=256`)
     than CPU (`0.172 ms`, `4.111 ms`).
  2. Converting `alpha_fit = jnp.asarray(alpha, ...)` before entering
     `_fit_scaled_tail`'s `jax.ensure_compile_time_eval()` block prevented
     compile-time loop folding for static concrete `order`, emitting runtime
     `stablehlo.while` loops into GPU HLO.
  3. `grid_calibrate_scalar` and `posterior_predictive` iterated in Python
     loops instead of `jax.vmap`, and no batched FSDE ensemble helper existed.
  4. `memory_scaling.py` tracked only host `ru_maxrss` and XLA temp bytes.
- Applied fixes:
  - Added checkpointed chunked `jax.lax.associative_scan` (`_apply_soe_parallel`,
    exposed via `soe_scan="auto"|"sequential"|"parallel"`, keeping `"auto"`
    parallel on GPU/TPU for `n >= 64` and sequential on CPU) with 32 MiB
    auto-chunk sizing (`max 256`) and real-dtype decay broadcasting.
  - Moved `a = jnp.asarray(alpha, dtype=fit_dtype)` inside
    `with jax.ensure_compile_time_eval():` in `_fit_scaled_tail` and forwarded
    raw `alpha` + `dtype` from `fractional.py`, eliminating runtime `while`
    loops for static `order` while keeping traced-order graphs `n`-independent.
  - Replaced Python grid loops in `grid_calibrate_scalar` and
    `posterior_predictive` with `jax.vmap`, added
    `hp.prob.simulate_stochastic_ensemble` (`(time, n_trajectories, ...)`),
    and extended `memory_scaling.py` with `device.memory_stats()` VRAM tracking
    plus `--suite crossover`.
- Observed RTX 5070 vs CPU results (`memory_scaling --suite crossover`):
  - `caputo_soe_parallel` cuts GPU latency vs `caputo_soe_sequential` from
    `10.177 ms -> 0.191 ms` (`n=2048, f=4`), `11.327 ms -> 0.760 ms`
    (`n=2048, f=256`), and `40.271 ms -> 2.815 ms` (`n=8192, f=256`).
  - `caputo_fft` (`8192x256`): `0.342 ms` GPU vs `17.400 ms` CPU (`50.82x`);
    `solver_vmap_b256_d16`: `2.179 ms` GPU vs `66.613 ms` CPU (`30.57x`);
    `simulate_stochastic_ensemble` (`256` traj): `0.874 ms` vs `2.747 ms` (`3.14x`).
  - Remaining limits: single tiny problems (`solver_single_d1`: `1.701 ms` GPU
    vs `1.156 ms` CPU) and un-jitted host-orchestrated `grid_calibrate_scalar` /
    `posterior_predictive` (`332.365 / 340.626 ms` GPU vs `263.775 / 255.370 ms`
    CPU due to per-call inner `jax.vmap` tracing) favor CPU/compiled calls;
    cuBLAS-backed `full`/`soe` allocate ~`128–136 MiB` CUDA workspace pools while
    `fft`/`short_memory` peak below `0.30 MiB` at `2048x4`.
- Dual-backend verification (`JAX_ENABLE_X64=0` / `memory_scaling`):
  targeted `test_gpu_and_parallel_features.py` + `test_soe_recursive.py` +
  `test_gpu_history_precision.py` passed `114/114` on both CPU and RTX 5070
  CUDA 13; `memory_scaling --suite operators --check` and
  `--suite crossover --check` exited `0` (`32/32` and `25/25` rows) on both CPU
  and RTX 5070 CUDA 13; full CPU (`1047.64s`) and RTX 5070 CUDA 13
  (`1891.81s`) `pytest` suites passed `1,300/1,300` (1 performance test
  deselected, passing separately in `1.19s` CPU / `1.47s` GPU).

## GPU-002 — SOE projected-gradient reverse-mode AD corruption under XLA:GPU autotuning

Discovery: 2026-12-09, full RTX 5070 Laptop GPU (`sm_120`, CUDA 13.0, driver
`580.196.07`, `jax 0.10.1`) verification on
`tests/unit/test_gpu_and_parallel_features.py::test_parallel_soe_empty_features_vmap_and_grad`.

- Symptoms & impact:
  With default `XLA_FLAGS` unset on RTX 5070, `jit(grad(..., argnums=(0, 1)))`
  and `jit(grad(..., argnums=1))` on SOE `order` returned corrupted
  non-deterministic derivatives (`4.80301507` / `8.61128612` vs finite-difference
  and eager reference `1.57997973` in `float64`, and `O(0.1–3.0)` errors in
  both `float64` and `float32`, including eager `float32` `jax.grad` because
  `jax.lax.fori_loop` compiles its `while` body). The defect affected
  `scaled_tail` (`l1` and `gl`), `legacy` (`l1`), and both `sequential` and
  `parallel` SOE scans identically, while forward SOE evaluation and
  forward-mode `jax.jvp` on `_fit_scaled_tail` were unaffected.
- Evidence & root cause (HLO and `XLA_FLAGS` bisect):
  - Across 7 `XLA_FLAGS` configurations x 3 fresh subprocesses each,
    `--xla_gpu_autotune_level=0` and `--xla_gpu_deterministic_ops=true` restored
    exact `1.57997973` on 3/3 runs, whereas disabling command buffers,
    `--xla_gpu_enable_triton_gemm=false`, and
    `--xla_gpu_enable_while_loop_double_buffering=false` still failed
    intermittently.
  - Inspection of compiled GPU HLO (`~164 KB`) showed that JAX differentiates
    `jnp.maximum(v, 0.0)` and `jnp.clip(v, 0.0, None)` inside the 400-step PGD
    `jax.lax.fori_loop` bodies (`src/hpfracc/ops/_soe.py:_fit_scaled_tail` and
    `src/hpfracc/ops/kernels.py:_nnls_projected`) via exact equality
    `compare(v, max(v, 0.0), EQ)`. XLA:GPU compiles the primal projection into
    a `kCustom` `__triton` block-level fusion (`%loop_maximum_fusion`) while
    rematerializing `v = c - (G @ c - rhs) * step` in a separate `kLoop` fusion
    for the VJP tape `dynamic-update-slice`. Under default autotuning, differing
    contraction reduction orders yield a `~1`-ULP discrepancy between the two
    fusions, flipping `v_2 == max(v_1, 0.0)` from `True` to `False` on strictly
    positive active poles and silently zeroing their gradients.
  - An audit of all `fori_loop`/`while_loop`/`lax.scan` and
    `maximum`/`minimum`/`clip`/`relu` sites across `src/hpfracc/` confirmed no
    other differentiable `maximum`/`clip` on floating-point matrix-vector
    reductions; 4 fresh GPU runs across `short_memory`, `_apply_soe`
    (`sequential`/`parallel`), `PredictorCorrector`, and
    `ImplicitPredictorCorrector` reverse-mode gradients had `0` mismatches.
- Applied fix:
  Replaced `jnp.maximum(..., 0.0)` in `_fit_scaled_tail` (`src/hpfracc/ops/_soe.py`)
  and `jnp.clip(..., 0.0, None)` in `_nnls_projected` (`src/hpfracc/ops/kernels.py`)
  with a threshold mask:
  `zeros = jnp.zeros_like(candidate); jnp.where(candidate <= zeros, zeros, candidate)`.
  This preserves primal values bitwise, preserves `NaN` propagation
  (`NaN <= 0.0` is `False`), keeps native `jvp`/`vjp`/`grad`/`vmap`/`jit`
  composability and `n`-independent traced graph size without `custom_vjp`, and
  avoids equality comparison across separate GPU fusions.
- Verification (targeted + full dual-backend):
  - Pre-patch standalone matrix across 8 fresh RTX 5070 subprocesses x 26
    configs (`float64`/`float32`, `l1`/`gl`, `n_poles` 4–20, `legacy` `l1`):
    `208/208` checks passed (`0` mismatches vs forward-mode `jvp` and
    `autotune_level=0`).
  - Targeted unit suites (`test_gpu_and_parallel_features.py`,
    `test_soe_recursive.py`, `test_gpu_history_precision.py`): `114 passed` on
    CPU (`79.48s`) and `114 passed` on RTX 5070 CUDA 13 (`175.96s`) with
    `XLA_FLAGS` unset; `5/5` fresh RTX 5070 subprocesses running
    `test_parallel_soe_empty_features_vmap_and_grad` and
    `test_soe_pgd_reverse_grad_matches_jvp_*` passed (`7 passed` each).
  - Full dual-backend verification: CPU (`validation_summary --check` `28/28`,
    `core_hardening --check` `12/12`, `history_validation --check` `8/8`,
    `memory_scaling` `operators`/`crossover`, 4x `scientific_acceptance --check`,
    operator/solver reports, 4 examples, `pytest -q` `1300 passed, 1 deselected`
    in `1047.64s`, `-m performance` `1 passed` in `1.19s`) and RTX 5070 CUDA 13
    with `XLA_FLAGS` unset (all matching benchmarks/reports/examples,
    `pytest -q` `1300 passed, 1 deselected` in `1891.81s`, `-m performance`
    `1 passed` in `1.47s`).
- Remaining limits:
  - Threshold masking assigns the canonical ReLU subgradient `0.0` (rather than
    `0.5`) at an exact `candidate == 0.0` tie.
  - Upstream XLA:GPU autotuning sensitivity remains for arbitrary external user
    code that applies `jnp.maximum`/`jnp.clip` to floating-point reductions
    inside compiled loops.
  - `legacy` `gl` SOE fitting solves ill-conditioned normal equations
    (`AtA + 1e-8 * I`, condition number `~1e10`) via `_least_squares_solve` and
    still exhibits up to `~1.5e-7` `float64` JVP sensitivity across autotuned
    reduction orders; tight reverse-vs-JVP determinism tests exclude `legacy` `gl`.
- Prevention lesson:
  Inside compiled GPU loops, avoid differentiating piecewise-linear projections
  via exact floating-point equality (`v == clip(v)`); formulate projections
  with an inequality predicate (`candidate <= zeros`) and verify reverse-mode
  `jax.jit(jax.grad(...))` against forward-mode `jax.jvp` under default
  `XLA_FLAGS` across multiple fresh GPU subprocesses.
