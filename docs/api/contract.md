# API Contract

The canonical import is:

```python
import hpfracc as hp
```

The v0.1 public namespace starts small: `hp.ops`, `hp.solvers`, `hp.config`,
`hp.typing`, `hp.metrics`, and `hp.experimental`.

HPFRACC is pre-alpha research software. Public APIs are intentionally small and
carry explicit stability tiers so users can decide what to depend on.

The [capability/evidence matrix](../validation/capabilities.md) records supported
order/grid/history combinations, precision and transformation limits, and the
specific evidence behind them.

## API Stability Tiers

| Tier | Meaning | Compatibility expectation |
| --- | --- | --- |
| Stable | Concepts that should remain recognizable across v0.x releases. | Changes should be rare and documented with migration notes. |
| Provisional | Usable v0.1 APIs whose signatures or metadata may change as validation improves. | Breaking changes are allowed before a stable release, but should be documented in the changelog. |
| Experimental | Exploratory APIs for differentiable, probabilistic, stochastic, or domain-specific workflows. | May change or be removed between minor alpha releases. Do not treat as stable research infrastructure. |
| Private | Implementation details, underscored helpers, and modules not listed in this contract. | No compatibility guarantee. |

Current assignments:

| API surface | Tier | Notes |
| --- | --- | --- |
| `import hpfracc as hp` | Stable | Canonical package import form. |
| `hp.ops`, `hp.solvers`, `hp.config`, `hp.cli`, `hp.typing`, `hp.metrics`, `hp.experimental` namespace names | Stable | Namespace names are part of the v0.1 package shape. Individual objects may be provisional or experimental. |
| Research-use-only project policy | Stable | HPFRACC is not clinical, diagnostic, or subject-specific decision software. |
| `hp.ops.caputo`, `hp.ops.riemann_liouville`, `hp.ops.grunwald_letnikov` | Provisional | Full-history reference implementations for v0.1 numerical validation. |
| `hp.ops.OperatorResult`, `hp.ops.OperatorInfo`, `hp.ops.OperatorFamily`, `hp.ops.FractionalOrder` | Provisional | Structured result and metadata contracts may evolve with provenance needs. |
| `hp.solvers.PredictorCorrector`, `hp.solvers.simulate` | Provisional | First fixed-step Caputo FDE solver surface. |
| `hp.solvers.ImplicitPredictorCorrector` | Provisional | Fixed-step implicit corrector with configurable residual diagnostics; fixed Newton iteration count. |
| `hp.solvers.NonUniformPredictorCorrector` | Provisional | Explicit full-history Caputo PECE on supplied strictly increasing nodes; scalar fractional order. |
| `hp.solvers.AdaptivePredictorCorrector` | Provisional | Adaptive explicit PECE with bounded attempts, padded output, and JIT-accessible completion/failure diagnostics. |
| `hp.solvers.BoundedForcing`, `hp.solvers.AdaptiveForcingQuadrature` | Experimental | Prescribed C2 forcing with a supplied global curvature bound; conditional full-history nodal interpolation envelope, excluding roundoff. |
| `hp.solvers.SimulationResult`, `hp.solvers.SolverInfo` | Provisional | Result metadata is public but may expand during Phase 6 provenance work. |
| `hp.config.Provenance`, `hp.config.ExperimentMetadata`, `hp.config.RuntimeTarget`, `hp.config.current_provenance`, `hp.config.ExperimentConfig`, `hp.config.ExperimentManifest`, `hp.config.run_experiment`, `hp.config.verify_manifest` | Provisional | Reproducibility metadata, typed config hashing, manifest serialization, and deterministic experiment runners. |
| `hp.cli.build_parser`, `hp.cli.main` | Provisional | Non-JAX-eager CLI entrypoint (`python -m hpfracc.cli`) for provenance, experiments, manifest checks, and validation suites. |
| `hp.nn` | Experimental | Differentiable `NeuralFODE` / `NeuralFSDE` wrappers, Caputo PINN residual losses, `GraphCoupledDynamics`, and minimal SGD utilities. |
| `hp.prob` | Experimental | Scalar-grid calibration, JAX-native VI/HMC with MCMC diagnostics, sample-based posterior predictive/PPC, SBC, and additive-noise FSDE helpers. |
| `hp.train` | Experimental | Pure-JAX `Trainer`, optimizers (`sgd`, `adam`, duck-typed Optax transforms), losses, callbacks, and pickle-free `.npz` checkpoints. |
| `hp.brain` | Experimental | Synthetic modular connectomes (`random_modular`, `Connectome`), `FractionalWilsonCowan`, and `PhantomBrain` wrappers carrying non-clinical guardrails. |
| `hp.observe` | Experimental | Synthetic `LinearLeadField` projection and deterministic/probabilistic `run` observation helper carrying non-clinical guardrails. |
| `hp.metrics` | Experimental | Trajectory, Welch spectral (`psd_slope`), uncertainty, and criticality (`dfa_exponent`, `avalanche_metrics`, `branching_ratio`, `criticality.report`) diagnostics separating point and interval estimates. |
| `hp.data` | Experimental | Multi-regime `RegimeSpec`, `generate_synthetic_eeg`, and pickle-free `.npz` `save_synthetic_dataset` / `load_synthetic_dataset` helpers (`SyntheticEEGDataset`). |
| `hp.viz.PlotArtifact`, `hp.viz.plot_trajectory`, `hp.viz.plot_spectrum`, `hp.viz.plot_connectome`, `hp.viz.plot_posterior`, `hp.viz.plot_benchmark` | Experimental | Dependency-free deterministic SVG rendering and optional duck-typed Matplotlib axes delegation carrying `NON_CLINICAL_DISCLAIMER`. |
| Underscored modules, helper functions, and implementation details | Private | Use documented namespace exports instead. |

## Provenance Metadata

Use `hp.config.current_provenance()` when a script, validation run, or report
needs runtime context:

```python
provenance = hp.config.current_provenance(
    config={"case": "operator_validation"},
)
print(provenance.to_dict())
```

The helper captures:

- HPFRACC package version;
- best-effort git commit hash, or `None` when git is unavailable;
- JAX backend and runtime target;
- JAX version and visible devices;
- JAX x64-enabled setting (actual array dtypes still need to be recorded);
- Python version and platform string;
- UTC timestamp;
- caller-supplied configuration values.

`Provenance.to_dict()` returns a JSON-compatible dictionary. Default
`Provenance()` construction remains available for deterministic tests and for
callers that want to supply every field explicitly.

Package import and metadata-only dataclass construction do not import JAX.
`current_provenance()` imports it lazily when runtime/device context is requested.

The code-level enum `hpfracc.stability.StabilityTier` records stability tier
names for internal documentation and tests. It is not exported at top level in
v0.1; users should treat the stability table above as the public contract.

## Operator Results

Fractional operators return raw arrays by default:

```python
dx = hp.ops.caputo(x, dt=0.01, order=0.5)
```

The optional ``history`` argument selects the history convolution strategy while
keeping the same output contract; real and complex signals are supported
uniformly across ``full``, ``fft``, ``short_memory``, and ``soe``.
``history="full"`` is the default and uses the
explicit dense lower-triangular reference.  ``history="fft"`` uses an
FFT-accelerated causal convolution (real FFTs for real operands and complex
FFTs when complex operands are supplied) that is mathematically equivalent on
uniform grids but ``O(n log n)`` instead of ``O(n^2)``.  ``history="short_memory"``
truncates the kernel to the most recent ``window_steps`` lags and, in the current
development tree, applies direct windowed convolution without a dense history
matrix. See the [approximation contract](../validation/windowed-history.md).
``history="soe"`` fits a sum-of-exponentials approximation to the discrete
kernel using ``soe_poles`` exponential terms, now applied through recursive
histories. The new optional ``soe_fit="scaled_tail"`` retains the first weight
exactly and fits positive L1 or cumulative-GL tails; ``soe_fit="legacy"`` retains
the released fitting policy. See the [SOE contract and evidence](../validation/soe-history.md):

```python
dx = hp.ops.caputo(x, dt=0.01, order=0.5, history="fft")
dx = hp.ops.caputo(x, dt=0.01, order=0.5, history="short_memory", window_steps=64)
dx = hp.ops.caputo(
    x,
    dt=0.01,
    order=0.5,
    history="soe",
    soe_poles=12,
    soe_t_max=1.0,
    soe_fit="scaled_tail",
    soe_scan="auto",
)
selection = hp.ops.select_soe_poles(0.5, 256, kernel="l1", tol=1e-3)
dx = hp.ops.caputo(
    x,
    dt=0.01,
    order=0.5,
    history="soe",
    soe_fit="scaled_tail",
    soe_tol=1e-3,
    soe_pole_candidates=(4, 8, 12, 16, 24, 32),
)
```

For `history="soe"`, optional `soe_scan` (`"auto"`, `"sequential"`,
`"parallel"`, default `"auto"`) selects the recursive SOE scan execution policy:
`"auto"` chooses the checkpointed chunked `jax.lax.associative_scan` path on
GPU/TPU when the recursive sequence length is at least `64` and sequential
`jax.lax.scan` on CPU or shorter lengths. For static concrete `order`,
`soe_fit="scaled_tail"` folds candidate fitting at compile time inside
`jax.ensure_compile_time_eval()`. All operator and SOE matrix contractions use
`precision="highest"` to prevent TF32 drift on accelerators. Regardless of scan
policy, `diagnostics["soe_application"]` reports `"recursive"` (or
`"empty_history"` at `n_time == 1`), alongside `diagnostics["soe_scan"]` and,
when parallel execution runs, `diagnostics["soe_chunk_size"]`.

For `history="soe"` with `soe_fit="scaled_tail"`, `hp.ops.select_soe_poles`
returns an `hp.ops.SOESelectionResult` containing
`hp.ops.SOECandidateResult` kernel error records against a concrete scalar
`tol`. Passing `soe_tol` (and optional `soe_pole_candidates`) directly to
`caputo`, `grunwald_letnikov`, or `riemann_liouville` requires `history="soe"`,
`soe_fit="scaled_tail"`, uniform grids, and a concrete scalar `order` (traced
orders are rejected); it raises `ValueError` if no candidate meets `soe_tol`
rather than silently falling back to full history.

`window_steps` for `history="short_memory"` requires an integer (`bool` and
non-integral types raise `ValueError`); integer values `<= 0` clamp to `1` per
[the windowed-history contract](../validation/windowed-history.md). Dense
`history="full"` and `history="fft"` convolutions follow IEEE-754 `0.0 * NaN`
semantics, so an isolated `NaN` in the input can propagate to earlier output
indices (unlike `short_memory` / `soe`).

New history methods remain opt-in and must be validated against the
``"full"`` reference before they are used as defaults.

When provenance or method metadata is needed, pass `return_info=True`:

```python
result = hp.ops.caputo(x, dt=0.01, order=0.5, history="fft", return_info=True)
dx = result.values
method = result.operator_info.method
history = result.operator_info.history
```

`OperatorInfo.method` distinguishes the active history policy (`full`, `fft`,
`short_memory`, `soe`), and `diagnostics` contains only keys relevant to that
policy with Python-float serialization in `to_dict()`.

## Solver Results

The first solver surface is a fixed-step Caputo predictor-corrector API:

```python
solver = hp.solvers.PredictorCorrector(dt=0.01, order=0.7)
result = hp.solvers.simulate(
    model=f,
    ts=ts,
    solver=solver,
    initial_state=y0,
    params=params,
)
```

Dynamics functions should accept:

```python
f(t, state, params, *, rng_key=None, inputs=None)
```

`result.latent_state` stores the simulated trajectory with the leading time
axis. `result.solver_info` records the method name, fractional order, step
size, step count, and diagnostics.

### Uniform Weight Evaluation

Both `hp.solvers.PredictorCorrector` and `hp.solvers.ImplicitPredictorCorrector`
accept `weight_evaluation="direct"` (default) or `weight_evaluation="stable"`.
The latter evaluates the same full-history coefficients through stable interval
moments. The selected value is recorded as `weight_evaluation` in
`solver_info.diagnostics`. Unknown values raise `ValueError`. See the
[uniform-weight contract and evidence](../validation/uniform-weights.md).

### Implicit Corrector Diagnostics

`hp.solvers.ImplicitPredictorCorrector` accepts `newton_iterations=3`,
`newton_rtol=1e-6`, and `newton_atol=1e-8`. Both tolerances must be finite and
positive. They assess the final algebraic residual, not the trajectory error,
and do not change the iteration count or trigger retries.

The following fields are in `result.solver_info.diagnostics`:

| Field | Meaning |
| --- | --- |
| `newton_converged` | Every attempted corrector step met the residual criterion. |
| `newton_failure_count` | Number of steps failing the criterion, including non-finite results. |
| `newton_nonfinite_count` | Steps with non-finite state, dynamics, or residual normalization. |
| `newton_step_converged` | Per-step flags; index zero corresponds to `ts[1]`. |
| `newton_scaled_residuals` | Per-step maximum componentwise scaled residuals. Values at most one pass. |
| `newton_max_scaled_residual` | Maximum over all steps; zero if no Newton steps were taken. |

Eager diagnostics use JSON-compatible scalars/lists. Non-finite residuals are
represented by `None` (JSON null), with explicit failure flags and counts.
Failures attach a message to `result.solver_info.warnings`; they do not raise
an exception or emit a Python warning. Under JIT, the numerical diagnostic
fields remain fixed-shape JAX arrays and non-finite residuals use positive
infinity. Compiled callers should return the flags alongside the trajectory;
data-dependent warning text is only available eagerly:

```python
def checked_simulation(params):
    result = hp.solvers.simulate(
        model=f, ts=ts, solver=implicit_solver, initial_state=y0, params=params,
    )
    return result.latent_state, result.solver_info.diagnostics["newton_converged"]
```

A single-node grid has no attempted Newton steps, so its convergence flag is
vacuously true. The flag is not a certificate of initial-state validity, root
uniqueness, conditioning, biological realism, or global integration accuracy.
See [the residual criterion](../theory/solvers.md#implicit-residual-criterion).

### Experimental Adaptive Subdivision Indicator

The default remains `error_estimator="step_doubling"`. Select the unreleased,
experimental safeguard explicitly:

```python
adaptive_solver = hp.solvers.AdaptivePredictorCorrector(
    order=0.5, rtol=1e-4, atol=1e-6, max_steps=512,
    error_estimator="subdivision",
)
```

It compares full, half, and quarter PECE trial endpoints with a maximum
componentwise normalized discrepancy, without Richardson rescaling, and uses
bounded-factor step proposals. It still retains the coarse solution on the
chosen mesh. The new mode detects the tested cubic pair-cancellation case, but
is not a calibrated local/global error bound. See
[the prototype and measured comparison](../validation/adaptive-subdivision.md).
Unknown estimator names raise `ValueError`; default formulas and public output
shape are unchanged.

### Adaptive Completion and Failure Status

`hp.solvers.AdaptivePredictorCorrector` treats `ts[0]` and `ts[-1]` as integration
bounds. It returns arrays of length `max_steps + 2`, padding unused entries with
the final retained time/state. `max_steps` is an **attempt** budget, including
rejected and terminating failed trials, not a requested number of output nodes.

Check `result.solver_info.diagnostics` before using a trajectory:

| Field | Meaning |
| --- | --- |
| `success`, `reached_t_end` | Completed at the requested endpoint with finite accepted trials. |
| `max_steps_reached` | Attempt budget exhausted before another terminal condition. False if the final allowed attempt succeeds. |
| `nonfinite_detected` | Initial state/dynamics/span or trial state/dynamics/error normalization was non-finite. |
| `step_size_underflow` | Lossy integer-bound conversion, unrepresentable required interior trial nodes (midpoint or quarters), or tolerance failure at the small-step threshold. |
| `n_accepted`, `n_rejected`, `n_attempted` | Counts satisfying `n_attempted = n_accepted + n_rejected`. |
| `n_nodes` | Initial node plus accepted steps. `solver_info.n_steps` is the accepted-step count. |
| `valid_mask` | Boolean array of length `max_steps + 2` selecting the initial node and accepted prefix. |
| `last_time`, `requested_t_end` | Final retained time and requested endpoint. |
| `time_bounds_representable` | Integer bounds survive conversion to the floating time dtype exactly; floating bounds require no integer conversion. |
| `minimum_step` | Small-step failure threshold, `1e-12 * abs(ts[-1] - ts[0])`. |
| `estimator`, `estimator_stability` | Selected indicator and its provisional/default or experimental/subdivision status. |
| `error_norm`, `trial_substeps` | `rms`, `2` for the default; `max`, `4` for subdivision. Substeps name the finest trial, not total work. |

Exactly one terminal condition is reported: success, budget exhaustion,
non-finite failure, or step-size failure. A non-finite initial condition stops
before any attempts; a finite, representable single-node input completes with zero
attempts. Lossy integer-bound conversion stops with a step-size failure before
any attempts, including when conversion collapses distinct endpoints. The
requested endpoint retains its pre-promotion integer value in the diagnostics.
History buffers preserve the precision of both the initial state and dynamics;
finiteness checks inspect the stored initial state, not just the input value.
Terminal failures preserve the retained prefix instead of appending the failed
trial. Eager failures attach a message to `solver_info.warnings`, without raising
or emitting Python warnings.

Counts, flags, times, and the mask are native scalars/lists eagerly and JAX
arrays under tracing; they are no longer replaced by `None` inside JIT. Return
the mask and success flag alongside the trajectory from a compiled wrapper:

```python
def checked_adaptive_simulation(params):
    result = hp.solvers.simulate(
        model=f, ts=ts, solver=adaptive_solver, initial_state=y0, params=params,
    )
    diagnostics = result.solver_info.diagnostics
    return result.latent_state, diagnostics["valid_mask"], diagnostics["success"]
```

Inside JIT, use the fixed-shape mask for reductions rather than dynamically
slicing at `n_nodes`. The mask indicates **unpadded entries**, not initial-state
validity or numerical accuracy. Dynamic warning text is eager-only. Failure-path
gradients are not guaranteed; the validated gradient contract is the successful
solution's frozen-mesh sensitivity. See
[adaptive termination semantics](../theory/solvers.md#adaptive-termination).

### Experimental Bounded Prescribed Forcing

`hp.solvers.AdaptiveForcingQuadrature` dispatches through `hp.solvers.simulate`
and requires `hp.solvers.BoundedForcing(q, curvature_bound=M)`. The prescribed
callable has signature `q(t, params, *, rng_key=None, inputs=None)` and no
evolving-state argument. `M` is a concrete nonnegative scalar/array bounding
`abs(q''(t))` componentwise throughout the interval and parameter domain used;
the library does not verify that assumption.

The solver takes scalar order, real float32/float64 bounds and initial states,
and full history. Its default settings are `rtol=0`, `atol=1e-5`,
`max_steps=1024`, `first_step=None` (one percent of the span), `safety=0.8`,
`min_factor=0.2`, `max_factor=5`. Tolerances require `rtol>=0`, `atol>0`.
`ts` supplies integration bounds; output has `max_steps+2` slots with
accepted-prefix masking and repeated-tail padding.

Diagnostics include `interpolation_error_bound` with the trajectory shape,
`curvature_bound`, `bound_scope="conditional_nodal_interpolation_error"`,
`roundoff_included=False`, completion/failure flags, attempt counts and
`valid_mask`. Step-size failure means an unrepresentable forward target or
an over-budget envelope at the minimum-step threshold. Failure retains the
accepted prefix; it never forces acceptance. Eager diagnostics export to JSON;
JIT wrappers return numerical fields and numeric diagnostics. Gradients freeze
the mesh and controller decisions.

See the [derivation, example and 60-case audit](../validation/bounded-forcing.md).
The conditional envelope covers accepted-node interpolation error, not roundoff,
forcing-evaluation error, dense output or general state-dependent FDEs.

## Model Results

The differentiable model wrappers start with `hp.nn.NeuralFODE` and
`hp.nn.NeuralFSDE`:

```python
model = hp.nn.NeuralFODE(dynamics=f, solver=solver)
loss = hp.nn.trajectory_mse(
    model,
    ts=ts,
    initial_state=y0,
    params=params,
    target=target,
)
```

Model parameters are explicit JAX pytrees. Both `hp.nn.NeuralFODE` and
`hp.nn.NeuralFSDE` return the shared `SimulationResult` contract, with optional
observed trajectories when an observation transform is supplied.
`hp.nn.NeuralFSDE` is restricted to `hp.solvers.PredictorCorrector` with
`order > 0.5` and `weight_evaluation="direct"`, supporting both single calls
and `ensemble(..., n_trajectories=...)`.

`hp.nn.GraphCoupledDynamics` combines nodewise local dynamics with an
`(n_nodes, n_nodes)` connectivity matrix across `"raw"`, `"diffusive"`, and
`"normalized_laplacian"` coupling modes (preserving `float32` inputs and
using `precision="highest"` contractions). `hp.nn.caputo_residual`,
`hp.nn.caputo_pinn_loss`, and `hp.nn.ansatz_pinn_loss` compute differentiable
Caputo PINN residuals and composite IC/observation objectives (defaulting to
`exclude_initial=True` at `t_0` where Caputo L1 evaluates to zero).

## Training Results

The experimental `hp.train` namespace provides minimal JAX-native optimization
without external optimizer dependencies:

```python
trainer = hp.train.Trainer(
    loss_fn,
    optimizer=hp.train.adam(1e-2),
    callbacks=(hp.train.EarlyStopping(patience=20),),
)
result = trainer.fit(init_params, n_steps=100)
```

- **Optimizers**: `hp.train.sgd`, `hp.train.adam`, `hp.train.apply_updates`,
  `hp.train.clip_by_global_norm`, `hp.train.SGDState`, `hp.train.AdamState`,
  `hp.train.Optimizer`, and `hp.train.as_optimizer` (accepting either built-in
  optimizers or Optax-compatible `(init, update)` transforms).
- **Losses & callbacks**: `hp.train.mse_loss`, `hp.train.weighted_mse_loss`,
  `hp.train.trajectory_loss`, `hp.train.ensemble_moment_loss`,
  `hp.train.HistoryCallback`, `hp.train.EarlyStopping`,
  `hp.train.NaNGuardCallback`, `hp.train.CheckpointCallback`,
  `hp.train.Callback`, and `hp.train.TrainStepInfo`.
- **Results & checkpoints**: `hp.train.Trainer` returns `hp.train.TrainResult`
  with attached `Provenance` and JSON-compatible `to_dict()` exports, halting
  cleanly and restoring the last finite parameters on non-finite objectives or
  gradients. `hp.train.save_checkpoint` and `hp.train.load_checkpoint` read and
  write pickle-free `.npz` + JSON archives carrying
  `hp.train.CheckpointData` and `hp.train.CheckpointMetadata`.

## Probabilistic Results

The experimental probabilistic namespace exposes small calibration and
posterior-predictive contracts:

```python
calibration = hp.prob.grid_calibrate_scalar(
    model,
    ts=ts,
    initial_state=y0,
    observations=observed,
    parameter_name="rate",
    parameter_grid=grid,
    noise_scale=0.05,
)
predictive = hp.prob.posterior_predictive(
    model,
    ts=ts,
    initial_state=y0,
    parameter_name="rate",
    parameter_grid=calibration.parameter_grid,
    weights=calibration.posterior_weights,
)
```

`hp.prob.CalibrationResult` and `hp.prob.PosteriorPredictiveResult` both attach
a `Provenance` record (`metadata`) and expose a JSON-compatible `to_dict()`
export. `hp.prob.grid_calibrate_scalar` and `hp.prob.posterior_predictive`
require a non-empty 1-D `parameter_grid` and vectorize trajectory evaluation via
`jax.vmap` (though host-orchestrated calls still trace per call rather than
acting as a cached JIT inference engine). `hp.prob.posterior_predictive`
normalizes positive weights directly in linear space and rejects negative,
all-zero, or non-finite weights; `hp.prob.gaussian_log_likelihood` enforces
shape equality and supports differentiation with respect to `noise_scale`.

`hp.prob.simulate_stochastic` returns `SimulationResult` with an experimental
warning in `solver_info` noting the shared per-interval normal-increment
discretisation (`O(h^(2*alpha-1))` drift-coupled variance bias) and records
`"weight_evaluation": "direct"` in `diagnostics`.

`hp.prob.simulate_stochastic_ensemble` vectorizes stochastic runs over
`n_trajectories` split PRNG keys via `jax.vmap`, returning `SimulationResult`
with leading time axis `(time, n_trajectories, *initial_state.shape)` and
recording `n_trajectories` and `"ensemble_axis": 1` in `diagnostics`.

Both `hp.prob.simulate_stochastic` and `hp.prob.simulate_stochastic_ensemble`
require an `hp.solvers.PredictorCorrector` instance (`TypeError` for other
solver types) with `weight_evaluation="direct"` (stable evaluation raises
`NotImplementedError`), preserve `float32` inputs even when `JAX_ENABLE_X64=1`,
and support tracer-safe gradients with respect to `alpha > 0.5`.

For JAX-native Bayesian inference without external MCMC/VI packages:

- **Variational inference**: `hp.prob.fit_vi` fits a mean-field Gaussian
  posterior over real numeric pytrees (using `hp.train.Trainer`, exact analytic
  Gaussian entropy, and antithetic MC gradients when `n_mc_samples` is even)
  and returns `hp.prob.VIResult`; `hp.prob.sample_vi` draws additional posterior
  samples from a fitted result.
- **HMC & chain diagnostics**: `hp.prob.HMCSampler` and `hp.prob.sample_hmc`
  run multi-chain velocity-Verlet leapfrog HMC with Nesterov dual-averaging
  warmup step-size adaptation (frozen before sampling), divergence guards,
  instance-local compiled kernel caching (`has_context=True` for reusable SBC),
  and `hp.prob.MCMCResult` outputs. `hp.prob.flatten_chains`,
  `hp.prob.split_rhat`, and `hp.prob.effective_sample_size` inspect leading
  `(n_chains, n_samples, ...)` pytrees.
- **Sample-based predictive & SBC validation**:
  `hp.prob.posterior_predictive_samples` evaluates deterministic or stochastic
  parameter sample rollouts with optional Gaussian observation noise;
  `hp.prob.posterior_predictive_check` returns `hp.prob.PPCResult` (empirical
  coverage, RMSE, MAE, mean interval width); and
  `hp.prob.simulation_based_calibration` runs Talts et al. rank tests over
  prior simulations and returns `hp.prob.SBCResult` with pure-JAX chi-squared
  p-values (`jax.scipy.special.gammaincc`), ECDF deviations, and rank-mean
  z-scores. Each result dataclass attaches `Provenance` metadata and
  JSON-compatible `to_dict()` exports while preserving `float32` parameter
  dtypes under `JAX_ENABLE_X64=1`.
- **Controlled Volterra–Lévy FSDEs, SOE resolvent & BlackJAX adapter
  (unreleased `v0.2.0` Milestone 1 on `main`)**:
  `hp.prob.InnovationSpec`, `hp.prob.validate_fractional_levy_admissibility`,
  `hp.prob.sample_symmetric_alpha_stable`, `hp.prob.sample_student_t`,
  `hp.prob.SmoothBasisSchedule`, `hp.prob.SOEErrorReport`,
  `hp.prob.SOEResolvent`, `hp.prob.fit_soe_resolvent`,
  `hp.prob.resolvent_kernel_reference`, `hp.prob.soe_resolvent_lalpha_error`,
  `hp.prob.simulate_volterra_fsde`, `hp.prob.simulate_soe_resolvent_fsde`,
  `hp.prob.as_blackjax_logdensity`, and `hp.prob.sample_blackjax_nuts` remain
  `Experimental` and enforce `order > 1 - 1 / tail_index` admissibility without
  adding new core runtime dependencies (`blackjax` is imported lazily only by
  `hp.prob.sample_blackjax_nuts`).

## Brain and Observation Results

The experimental Phase C C1 surfaces build on the core Caputo solvers without
implying biological or clinical realism:

- `hp.brain.random_modular` constructs synthetic block-modular connectomes as
  `hp.brain.Connectome` (supporting `"spectral_radius"`, `"row_sum"`, and
  `"none"` normalization while preserving `float32` operands).
- `hp.brain.FractionalWilsonCowan` evaluates excitatory-inhibitory neural-mass
  dynamics with `precision="highest"` contractions and `jacobian(...)`
  sensitivities.
- `hp.observe.LinearLeadField` and `hp.observe.run` project latent node
  trajectories through a linear synthetic sensor map in `"deterministic"` or
  `"probabilistic"` mode, returning `hp.observe.ObservationResult`. Unreleased
  `v0.2.0` Milestone 1 on `main` adds `hp.observe.TwoStageSynapticFilter` and
  `hp.observe.AffineObservationMap` (`Experimental`).
- `hp.brain.PhantomBrain` composes connectome, node model, and sensor
  observation into `dynamics(...)` (compatible with `hp.solvers.simulate`)
  and `simulate(...)`, returning `hp.brain.PhantomSimulationResult`. Every
  `Connectome`, `ObservationResult`, and `PhantomSimulationResult` attaches
  `disclaimer = hp.brain.NON_CLINICAL_DISCLAIMER`, `Provenance`, and a
  JSON-compatible `to_dict()` export. See
  [brain and observation theory](../theory/brain_models.md).

## Criticality Metrics and Synthetic Data

The experimental `hp.metrics` and `hp.data` layers provide model-relative
summary diagnostics and dataset generation without clinical claims:

- **Summary & spectral metrics**: `hp.metrics.trajectory_summary` returns
  `hp.metrics.TrajectorySummaryResult`, `hp.metrics.uncertainty_summary` returns
  `hp.metrics.UncertaintySummaryResult`, `hp.metrics.power_spectral_density`
  returns `hp.metrics.SpectralDensityResult`, and `hp.metrics.psd_slope` fits
  the signed log-log slope returning `hp.metrics.MetricEstimate`.
- **Criticality suite**: `hp.metrics.criticality.report` computes requested
  metrics (`"psd_slope"`, `"dfa"`, `"avalanche"`, `"branching_ratio"`, also
  exported via `hp.metrics.dfa_exponent`, `hp.metrics.avalanche_metrics`, and
  `hp.metrics.branching_ratio`) and returns `hp.metrics.CriticalityReport`
  explicitly separating `point_estimates` from `interval_estimates`, setting
  `valid=False` and `point=None` on degenerate inputs. See
  [criticality metrics theory](../theory/criticality_metrics.md).
- **Synthetic EEG-like datasets**: `hp.data.default_regime_specs`,
  `hp.data.RegimeSpec`, `hp.data.generate_synthetic_eeg`,
  `hp.data.save_synthetic_dataset`, and `hp.data.load_synthetic_dataset`
  produce and serialize pickle-free `.npz` `hp.data.SyntheticEEGDataset` archives
  preserving `float32` arrays, `disclaimer`, and `Provenance`.

## Experiment Infrastructure, CLI, and Visualization

- **Typed configs and manifests**: `hp.config.ExperimentConfig` serializes
  deterministic canonical JSON (`config_sha256()`), validates finite JSON-safe
  parameters/solver settings without pickle, and pairs with
  `hp.config.run_experiment` across `hp.config.SUPPORTED_WORKFLOWS`
  (`"fode_recovery"`, `"probabilistic_vi_hmc"`, `"phantom_criticality"`).
  `hp.config.ExperimentManifest` and `hp.config.verify_manifest` record and
  verify config hashes, SHA-256 digests of generated JSON/SVG/`.npz` artifacts,
  runtime `Provenance`, and non-clinical disclaimers.
- **Command-line interface**: `hp.cli.build_parser` and `hp.cli.main` (also
  invokable via `python -m hpfracc.cli`) provide `info`, `run-experiment`,
  `verify-manifest`, and `validate` subcommands without importing JAX until
  numerical execution or `info` is requested.
- **Dependency-free SVG visualization**: `hp.viz.plot_trajectory`,
  `hp.viz.plot_spectrum`, `hp.viz.plot_connectome`, `hp.viz.plot_posterior`,
  and `hp.viz.plot_benchmark` render deterministic pure-Python SVG
  `hp.viz.PlotArtifact` containers with optional caller-supplied Matplotlib `ax`
  delegation, `Provenance`, and `hp.brain.NON_CLINICAL_DISCLAIMER`.
- `hp.experimental`: staging namespace for APIs not yet promoted to provisional.
