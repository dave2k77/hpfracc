# Python API Reference (Docstrings)

Auto-generated directly from source docstrings via
[mkdocstrings](https://mkdocstrings.github.io/). For a compact stability-tier
overview and design invariants, see [Quick Reference](reference.md) and
[API Contract & Stability](contract.md).

> **Research Software & Non-Clinical Notice:** Core operator and solver APIs
> carry `Provisional` stability. Neural, training, probabilistic, Volterra,
> brain, observation, metrics, synthetic data, and visualization APIs are
> `Experimental` and strictly non-clinical under
> [Domain Model Guardrails](../developer/domain-model-guardrails.md).

## Fractional Operators (`hp.ops`)

::: hpfracc.ops.caputo
::: hpfracc.ops.riemann_liouville
::: hpfracc.ops.grunwald_letnikov
::: hpfracc.ops.select_soe_poles
::: hpfracc.ops.caputo_power_law
::: hpfracc.ops.riemann_liouville_power_law
::: hpfracc.ops.validate_order
::: hpfracc.ops.OperatorResult
::: hpfracc.ops.OperatorInfo
::: hpfracc.ops.OperatorFamily
::: hpfracc.ops.HistoryMethod
::: hpfracc.ops.FractionalOrder
::: hpfracc.ops.SOECandidateResult
::: hpfracc.ops.SOESelectionResult

## Deterministic Solvers (`hp.solvers`)

::: hpfracc.solvers.simulate
::: hpfracc.solvers.PredictorCorrector
::: hpfracc.solvers.ImplicitPredictorCorrector
::: hpfracc.solvers.NonUniformPredictorCorrector
::: hpfracc.solvers.AdaptivePredictorCorrector
::: hpfracc.solvers.BoundedForcing
::: hpfracc.solvers.AdaptiveForcingQuadrature
::: hpfracc.solvers.SimulationResult
::: hpfracc.solvers.SolverInfo

## Configuration, Provenance & CLI (`hp.config`, `hp.cli`)

::: hpfracc.config.RuntimeTarget
::: hpfracc.config.Provenance
::: hpfracc.config.current_provenance
::: hpfracc.config.ExperimentMetadata
::: hpfracc.config.ExperimentConfig
::: hpfracc.config.ExperimentManifest
::: hpfracc.config.run_experiment
::: hpfracc.config.verify_manifest
::: hpfracc.cli.build_parser
::: hpfracc.cli.main

## Differentiable SciML (`hp.nn`)

::: hpfracc.nn.NeuralFODE
::: hpfracc.nn.NeuralFSDE
::: hpfracc.nn.GraphCoupledDynamics
::: hpfracc.nn.caputo_residual
::: hpfracc.nn.caputo_pinn_loss
::: hpfracc.nn.ansatz_pinn_loss
::: hpfracc.nn.mse_loss
::: hpfracc.nn.trajectory_mse
::: hpfracc.nn.sgd_step

## Pure-JAX Training (`hp.train`)

::: hpfracc.train.Trainer
::: hpfracc.train.TrainResult
::: hpfracc.train.Optimizer
::: hpfracc.train.sgd
::: hpfracc.train.adam
::: hpfracc.train.SGDState
::: hpfracc.train.AdamState
::: hpfracc.train.apply_updates
::: hpfracc.train.as_optimizer
::: hpfracc.train.clip_by_global_norm
::: hpfracc.train.mse_loss
::: hpfracc.train.weighted_mse_loss
::: hpfracc.train.trajectory_loss
::: hpfracc.train.ensemble_moment_loss
::: hpfracc.train.Callback
::: hpfracc.train.TrainStepInfo
::: hpfracc.train.HistoryCallback
::: hpfracc.train.EarlyStopping
::: hpfracc.train.NaNGuardCallback
::: hpfracc.train.CheckpointCallback
::: hpfracc.train.CheckpointData
::: hpfracc.train.CheckpointMetadata
::: hpfracc.train.save_checkpoint
::: hpfracc.train.load_checkpoint

## Probabilistic Inference & Stochastic FSDEs (`hp.prob`)

### Additive-Noise FSDEs & Scalar Calibration

::: hpfracc.prob.simulate_stochastic
::: hpfracc.prob.simulate_stochastic_ensemble
::: hpfracc.prob.gaussian_log_likelihood
::: hpfracc.prob.grid_calibrate_scalar
::: hpfracc.prob.posterior_predictive
::: hpfracc.prob.normalize_log_weights
::: hpfracc.prob.weighted_quantile
::: hpfracc.prob.CalibrationResult
::: hpfracc.prob.PosteriorPredictiveResult

### Variational Inference, HMC, PPC & SBC

::: hpfracc.prob.fit_vi
::: hpfracc.prob.sample_vi
::: hpfracc.prob.VIResult
::: hpfracc.prob.HMCSampler
::: hpfracc.prob.sample_hmc
::: hpfracc.prob.MCMCResult
::: hpfracc.prob.flatten_chains
::: hpfracc.prob.split_rhat
::: hpfracc.prob.effective_sample_size
::: hpfracc.prob.posterior_predictive_samples
::: hpfracc.prob.posterior_predictive_check
::: hpfracc.prob.PPCResult
::: hpfracc.prob.simulation_based_calibration
::: hpfracc.prob.SBCResult

### Controlled Volterra–Lévy FSDEs, SOE Resolvent & BlackJAX (v0.2.0 M1)

::: hpfracc.prob.InnovationSpec
::: hpfracc.prob.validate_fractional_levy_admissibility
::: hpfracc.prob.sample_symmetric_alpha_stable
::: hpfracc.prob.sample_student_t
::: hpfracc.prob.SmoothBasisSchedule
::: hpfracc.prob.SOEErrorReport
::: hpfracc.prob.SOEResolvent
::: hpfracc.prob.fit_soe_resolvent
::: hpfracc.prob.resolvent_kernel_reference
::: hpfracc.prob.soe_resolvent_lalpha_error
::: hpfracc.prob.simulate_volterra_fsde
::: hpfracc.prob.simulate_soe_resolvent_fsde
::: hpfracc.prob.as_blackjax_logdensity
::: hpfracc.prob.sample_blackjax_nuts

## Brain & Observation Models (`hp.brain`, `hp.observe`)

::: hpfracc.brain.Connectome
::: hpfracc.brain.random_modular
::: hpfracc.brain.FractionalWilsonCowan
::: hpfracc.brain.PhantomBrain
::: hpfracc.brain.PhantomSimulationResult
::: hpfracc.observe.LinearLeadField
::: hpfracc.observe.run
::: hpfracc.observe.ObservationResult
::: hpfracc.observe.TwoStageSynapticFilter
::: hpfracc.observe.AffineObservationMap

## Metrics & Synthetic Data (`hp.metrics`, `hp.data`)

::: hpfracc.metrics.trajectory_summary
::: hpfracc.metrics.TrajectorySummaryResult
::: hpfracc.metrics.uncertainty_summary
::: hpfracc.metrics.UncertaintySummaryResult
::: hpfracc.metrics.power_spectral_density
::: hpfracc.metrics.SpectralDensityResult
::: hpfracc.metrics.psd_slope
::: hpfracc.metrics.criticality.report
::: hpfracc.metrics.CriticalityReport
::: hpfracc.metrics.MetricEstimate
::: hpfracc.metrics.dfa_exponent
::: hpfracc.metrics.avalanche_metrics
::: hpfracc.metrics.branching_ratio
::: hpfracc.data.RegimeSpec
::: hpfracc.data.default_regime_specs
::: hpfracc.data.generate_synthetic_eeg
::: hpfracc.data.SyntheticEEGDataset
::: hpfracc.data.save_synthetic_dataset
::: hpfracc.data.load_synthetic_dataset

## Visualization (`hp.viz`)

::: hpfracc.viz.PlotArtifact
::: hpfracc.viz.plot_trajectory
::: hpfracc.viz.plot_spectrum
::: hpfracc.viz.plot_connectome
::: hpfracc.viz.plot_posterior
::: hpfracc.viz.plot_benchmark

## Shared Typing (`hp.typing`)

::: hpfracc.typing.DynamicsFn
::: hpfracc.typing.StateTransform
