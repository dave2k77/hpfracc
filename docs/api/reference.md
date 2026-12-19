# API Reference

Canonical entry point:

```python
import hpfracc as hp
```

Every public module and symbol below carries an explicit stability tier defined
in [API Contract](contract.md#api-stability-tiers) (`Stable`, `Provisional`,
`Experimental`, or `Private`). For full docstring-rendered signatures,
parameter tables, and expandable source code, see the
[Python API Reference (Docstrings)](python_api.md). HPFRACC is research software
only; brain, observation, criticality, synthetic data, and plotting surfaces are
non-clinical and experimental.

Package import (`import hpfracc as hp`), metadata dataclasses
(`hp.config.Provenance`, `hp.config.ExperimentMetadata`,
`hp.config.ExperimentConfig`), CLI parsing (`hp.cli.build_parser`), and pure-Python
SVG plotting (`hp.viz`) do not eagerly import `jax`.

---

## Top-Level Surface (`hp`)

- `hp.__version__` (`Stable` string) — package version (`"0.1.0.post1"`).
- `hp.ops` (`Stable` namespace) — uniform/nonuniform fractional derivatives and SOE helpers.
- `hp.solvers` (`Stable` namespace) — deterministic Caputo FDE solvers and result containers.
- `hp.config` (`Stable` namespace) — runtime provenance, experiment configs, manifests, and workflow runner.
- `hp.cli` (`Provisional` namespace) — non-JAX-eager CLI (`python -m hpfracc.cli`).
- `hp.nn` (`Experimental` namespace) — differentiable `NeuralFODE` / `NeuralFSDE`, PINN losses, and graph coupling.
- `hp.train` (`Experimental` namespace) — pure-JAX `Trainer`, optimizers, losses, callbacks, and `.npz` checkpoints.
- `hp.prob` (`Experimental` namespace) — VI, HMC, diagnostics, predictive checks, SBC, and additive FSDEs.
- `hp.brain` (`Experimental` namespace) — synthetic modular connectomes, Wilson-Cowan nodes, and `PhantomBrain`.
- `hp.observe` (`Experimental` namespace) — synthetic linear EEG lead-field maps and observation runner.
- `hp.metrics` (`Stable` namespace name; `Experimental` functions) — trajectory, Welch PSD, uncertainty, and criticality diagnostics.
- `hp.data` (`Experimental` namespace) — multi-regime synthetic EEG dataset generator and pickle-free `.npz` I/O.
- `hp.viz` (`Experimental` namespace) — pure-Python deterministic SVG plotting helpers with optional Matplotlib hooks.
- `hp.typing` (`Provisional` namespace) — shared type aliases and `DynamicsFn` protocol.
- `hp.experimental` (`Experimental` namespace) — staging namespace (`__all__ == []`).

---

## `hp.ops` — Fractional Operators (`Provisional`)

All discrete operators act along the leading time axis `(time, ...)` and use
`precision="highest"` for dense and SOE matrix contractions. Order range is
`0 < alpha < 1`. Real and complex signals are supported on uniform grids.

- `hp.ops.caputo(x, *, dt=..., t=..., order=..., history="full", window_steps=..., soe_poles=..., soe_t_max=..., soe_fit="legacy", soe_scan="auto", soe_tol=..., soe_pole_candidates=..., return_info=False)`
  — Caputo L1 derivative (`full`, `fft`, `short_memory`, `soe`, or nonuniform scalar `t=`).
- `hp.ops.riemann_liouville` — uniform Riemann-Liouville derivative using GL weights (`full`, `fft`, `short_memory`, `soe`).
- `hp.ops.grunwald_letnikov` — uniform Grunwald-Letnikov derivative (`full`, `fft`, `short_memory`, `soe`).
- `hp.ops.select_soe_poles` — greedy / bounded candidate search over `soe_pole_candidates` for `soe_fit="scaled_tail"` against a concrete kernel error tolerance `tol`.
- `hp.ops.caputo_power_law`, `hp.ops.riemann_liouville_power_law` — analytic `t**p` reference helpers (non-negative powers avoid `Gamma` overflow above `170`).
- `hp.ops.validate_order` — validates scalar `0 < order < 1`.
- Types & containers:
  - `hp.ops.OperatorResult`, `hp.ops.OperatorInfo`, `hp.ops.OperatorFamily`, `hp.ops.HistoryMethod`, `hp.ops.FractionalOrder`
  - `hp.ops.SOECandidateResult`, `hp.ops.SOESelectionResult`

---

## `hp.solvers` — Deterministic Caputo FDE Solvers (`Provisional` / `Experimental`)

Solvers follow the fixed dynamics signature `f(t, state, params, *, rng_key=None, inputs=None)`
and return `hp.solvers.SimulationResult` carrying `hp.solvers.SolverInfo`. All
current deterministic solvers use scalar order `0 < alpha < 1` and full history.

- `hp.solvers.simulate(*, model, ts, solver, initial_state, params=None, rng_key=None, inputs=None)` (`Provisional`) — main FDE integration entrypoint.
- `hp.solvers.PredictorCorrector` (`Provisional`) — uniform explicit PECE solver with `weight_evaluation="direct" | "stable"`.
- `hp.solvers.ImplicitPredictorCorrector` (`Provisional`) — uniform fixed-step implicit corrector with fixed Newton iterations and per-step residual diagnostics (`newton_converged`, `newton_scaled_residuals`, `newton_nonfinite_count`).
- `hp.solvers.NonUniformPredictorCorrector` (`Provisional`) — explicit PECE on supplied strictly increasing grids using stable interval moments.
- `hp.solvers.AdaptivePredictorCorrector` (`Provisional`) — step-doubling or opt-in `error_estimator="subdivision"` adaptive PECE with fixed-shape padded output and `valid_mask`.
- `hp.solvers.BoundedForcing`, `hp.solvers.AdaptiveForcingQuadrature` (`Experimental`) — conditional C2 prescribed-forcing quadrature with caller-supplied global curvature bound.
- `hp.solvers.SimulationResult`, `hp.solvers.SolverInfo` (`Provisional`) — structured trajectory and solver diagnostic containers with `.to_dict()`.

---

## `hp.config` & `hp.cli` — Provenance, Configs, Manifests, and CLI (`Provisional`)

- `hp.config.RuntimeTarget` (`CPU`, `GPU`, `TPU`) — v0.1 runtime target `StrEnum`.
- `hp.config.Provenance` — frozen dataclass capturing `package_version`, `commit_hash`, `backend`, `runtime_target`, `timestamp_utc`, and `config`.
- `hp.config.current_provenance(*, commit_hash=None, timestamp_utc=None, config=None)` — lazily inspects JAX backend, devices, `x64` state, and git revision.
- `hp.config.ExperimentMetadata` — minimal metadata dataclass for named runs.
- `hp.config.SUPPORTED_WORKFLOWS` — `("fode_recovery", "probabilistic_vi_hmc", "phantom_criticality")`.
- `hp.config.ExperimentConfig` — typed, JSON-safe, hashable config (`canonical_json`, `config_sha256`, `to_metadata`, `save`, `load`, `from_dict`).
- `hp.config.ExperimentManifest` — reproducibility bundle (`config`, `provenance`, `config_sha256`, `summary`, `artifacts`, `artifact_sha256`, `disclaimer`, `save`, `load`, `from_dict`, `to_dict`).
- `hp.config.run_experiment(config, *, output_dir=None, manifest_path=None, write_plots=True)` — runs a supported workflow and optionally writes verified report, SVG, `.npz`, and manifest files.
- `hp.config.verify_manifest(manifest, *, base_dir=None)` — validates config SHA-256, file existence/digests, provenance, and disclaimer.
- `hp.cli.build_parser`, `hp.cli.main` — CLI interface (`python -m hpfracc.cli`) with subcommands `info`, `run-experiment`, `verify-manifest`, and `validate --suite numerical|criticality|inference|scaling|all`.

---

## `hp.nn` & `hp.train` — Differentiable SciML and Training (`Experimental`)

### `hp.nn`

- `hp.nn.NeuralFODE` — pytree-explicit wrapper around `hp.solvers.simulate` with optional `observe` map.
- `hp.nn.NeuralFSDE` — stochastic additive-noise wrapper (`1/2 < alpha < 1`, single and batched `ensemble` rollouts).
- `hp.nn.GraphCoupledDynamics` — graph-coupled dynamics on `(n_nodes, n_nodes)` connectivity (`"raw"`, `"diffusive"`, and zero-degree-safe `"normalized_laplacian"` with `precision="highest"`).
- `hp.nn.caputo_residual`, `hp.nn.caputo_pinn_loss`, `hp.nn.ansatz_pinn_loss` — Caputo collocation residuals supporting uniform `full`/`fft`/`soe` and nonuniform `t=` grids.
- `hp.nn.mse_loss`, `hp.nn.trajectory_mse`, `hp.nn.sgd_step` — lightweight loss and single-step training helpers.

### `hp.train`

- `hp.train.Trainer`, `hp.train.TrainResult` — JIT-compiled optimization loop for deterministic `loss(params)` or stochastic `loss(params, rng_key)` objectives, restoring finite `best_params`.
- Optimizers: `hp.train.Optimizer`, `hp.train.sgd`, `hp.train.adam`, `hp.train.SGDState`, `hp.train.AdamState`, `hp.train.apply_updates`, `hp.train.as_optimizer`, `hp.train.clip_by_global_norm` (Optax `(init, update)` duck-type compatible).
- Losses: `hp.train.mse_loss`, `hp.train.weighted_mse_loss`, `hp.train.trajectory_loss`, `hp.train.ensemble_moment_loss`.
- Callbacks & persistence: `hp.train.Callback`, `hp.train.TrainStepInfo`, `hp.train.HistoryCallback`, `hp.train.EarlyStopping`, `hp.train.NaNGuardCallback`, `hp.train.CheckpointCallback`, `hp.train.CheckpointData`, `hp.train.CheckpointMetadata`, `hp.train.save_checkpoint`, `hp.train.load_checkpoint` (pickle-free `.npz` + JSON).

---

## `hp.prob` — Probabilistic Inference, Diagnostics, and FSDEs (`Experimental`)

- Stochastic FDEs (`1/2 < alpha < 1`, `weight_evaluation="direct"`): `hp.prob.simulate_stochastic`, `hp.prob.simulate_stochastic_ensemble`.
- Scalar-grid calibration: `hp.prob.gaussian_log_likelihood`, `hp.prob.grid_calibrate_scalar`, `hp.prob.posterior_predictive`, `hp.prob.normalize_log_weights`, `hp.prob.weighted_quantile`, `hp.prob.CalibrationResult`, `hp.prob.PosteriorPredictiveResult`.
- Variational Inference (mean-field Gaussian): `hp.prob.fit_vi`, `hp.prob.sample_vi`, `hp.prob.VIResult`.
- HMC & MCMC convergence: `hp.prob.HMCSampler`, `hp.prob.sample_hmc`, `hp.prob.MCMCResult`, `hp.prob.flatten_chains`, `hp.prob.split_rhat`, `hp.prob.effective_sample_size`.
- Posterior validation & calibration: `hp.prob.posterior_predictive_samples`, `hp.prob.posterior_predictive_check`, `hp.prob.PPCResult`, `hp.prob.simulation_based_calibration`, `hp.prob.SBCResult`.
- Controlled Volterra–Lévy FSDEs, SOE resolvent & BlackJAX (`Experimental`, unreleased `v0.2.0` Milestone 1 on `main`):
  - Innovations & admissibility: `hp.prob.InnovationSpec`, `hp.prob.validate_fractional_levy_admissibility`, `hp.prob.sample_symmetric_alpha_stable`, `hp.prob.sample_student_t`.
  - Schedules & resolvent solvers: `hp.prob.SmoothBasisSchedule`, `hp.prob.SOEErrorReport`, `hp.prob.SOEResolvent`, `hp.prob.fit_soe_resolvent`, `hp.prob.resolvent_kernel_reference`, `hp.prob.soe_resolvent_lalpha_error`, `hp.prob.simulate_volterra_fsde`, `hp.prob.simulate_soe_resolvent_fsde`.
  - Optional lazy BlackJAX adapter: `hp.prob.as_blackjax_logdensity`, `hp.prob.sample_blackjax_nuts`.

---

## `hp.brain`, `hp.observe`, `hp.metrics`, `hp.data`, `hp.viz` (`Experimental`)

All domain-layer results carry `NON_CLINICAL_DISCLAIMER` and `Provenance`; see
[Domain Model Guardrails](../developer/domain-model-guardrails.md).

### `hp.brain` & `hp.observe`

- `hp.brain.NON_CLINICAL_DISCLAIMER` — canonical non-clinical notice.
- `hp.brain.random_modular`, `hp.brain.Connectome` (submodule `hp.brain.connectomes`) — synthetic block-modular graphs (`"spectral_radius"`, `"row_sum"`, `"none"`).
- `hp.brain.FractionalWilsonCowan` (submodule `hp.brain.node_models`) — coupled E/I node ODE/FDE RHS and analytic `jacobian`.
- `hp.brain.PhantomBrain`, `hp.brain.PhantomSimulationResult` (submodule `hp.brain.phantom`) — end-to-end latent simulation and optional sensor projection.
- `hp.observe.LinearLeadField`, `hp.observe.run`, `hp.observe.ObservationResult` (submodule `hp.observe.eeg`) — linear latent-to-sensor projection (`"deterministic"` / `"probabilistic"`).
- `hp.observe.TwoStageSynapticFilter`, `hp.observe.AffineObservationMap` (unreleased `v0.2.0` Milestone 1 on `main`) — exact held-input second-order alpha-function filter and composite affine observation map.

### `hp.metrics`

- Trajectory & uncertainty (`hp.metrics.trajectory`, `hp.metrics.uncertainty`): `hp.metrics.trajectory_summary`, `hp.metrics.TrajectorySummaryResult`, `hp.metrics.uncertainty_summary`, `hp.metrics.UncertaintySummaryResult`.
- Spectral (`hp.metrics.spectral`): `hp.metrics.power_spectral_density`, `hp.metrics.SpectralDensityResult`, `hp.metrics.psd_slope`.
- Criticality (`hp.metrics.criticality`): `hp.metrics.criticality.report`, `hp.metrics.CriticalityReport`, `hp.metrics.MetricEstimate`, `hp.metrics.dfa_exponent`, `hp.metrics.avalanche_metrics`, `hp.metrics.branching_ratio`. Degenerate or insufficient inputs return `point=None`, `valid=False`.

### `hp.data`

- Submodule `hp.data.synthetic`: `hp.data.RegimeSpec`, `hp.data.default_regime_specs`, `hp.data.generate_synthetic_eeg`, `hp.data.SyntheticEEGDataset`, `hp.data.save_synthetic_dataset`, `hp.data.load_synthetic_dataset`.

### `hp.viz`

- Dependency-free deterministic SVG renderers (accepting optional caller-supplied Matplotlib `ax`):
  `hp.viz.PlotArtifact`, `hp.viz.plot_trajectory`, `hp.viz.plot_spectrum`, `hp.viz.plot_connectome`, `hp.viz.plot_posterior`, `hp.viz.plot_benchmark`.

---

## `hp.typing` & `hp.experimental`

- `hp.typing.ArrayLike`, `hp.typing.PyTree`, `hp.typing.PRNGKey`, `hp.typing.DynamicsFn`, `hp.typing.StateTransform`.
- `hp.experimental` — empty staging namespace reserved for pre-contract sketches.
