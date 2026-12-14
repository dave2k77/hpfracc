from __future__ import annotations

import hpfracc as hp


def test_public_namespaces_are_exported() -> None:
    assert hp.__version__ == "0.1.0.post1"
    assert hp.ops is not None
    assert hp.solvers is not None
    assert hp.solvers.PredictorCorrector is not None
    assert hp.solvers.ImplicitPredictorCorrector is not None
    assert hp.solvers.NonUniformPredictorCorrector is not None
    assert hp.solvers.AdaptivePredictorCorrector is not None
    assert hp.solvers.AdaptiveForcingQuadrature is not None
    assert hp.solvers.BoundedForcing is not None
    assert hp.solvers.simulate is not None
    assert hp.nn.NeuralFODE is not None
    assert hp.prob.grid_calibrate_scalar is not None
    assert hp.prob.fit_vi is not None
    assert hp.prob.sample_vi is not None
    assert hp.prob.VIResult is not None
    assert hp.prob.HMCSampler is not None
    assert hp.prob.sample_hmc is not None
    assert hp.prob.MCMCResult is not None
    assert hp.prob.flatten_chains is not None
    assert hp.prob.split_rhat is not None
    assert hp.prob.effective_sample_size is not None
    assert hp.prob.posterior_predictive_samples is not None
    assert hp.prob.posterior_predictive_check is not None
    assert hp.prob.PPCResult is not None
    assert hp.prob.simulation_based_calibration is not None
    assert hp.prob.SBCResult is not None
    assert hp.prob.InnovationSpec is not None
    assert hp.prob.SmoothBasisSchedule is not None
    assert hp.prob.SOEResolvent is not None
    assert hp.prob.SOEErrorReport is not None
    assert hp.prob.validate_fractional_levy_admissibility is not None
    assert hp.prob.sample_symmetric_alpha_stable is not None
    assert hp.prob.sample_student_t is not None
    assert hp.prob.simulate_volterra_fsde is not None
    assert hp.prob.fit_soe_resolvent is not None
    assert hp.prob.resolvent_kernel_reference is not None
    assert hp.prob.soe_resolvent_lalpha_error is not None
    assert hp.prob.simulate_soe_resolvent_fsde is not None
    assert hp.prob.as_blackjax_logdensity is not None
    assert hp.prob.sample_blackjax_nuts is not None
    assert hp.config is not None
    assert hp.config.ExperimentConfig is not None
    assert hp.config.ExperimentManifest is not None
    assert hp.config.run_experiment is not None
    assert hp.config.verify_manifest is not None
    assert hp.cli is not None
    assert hp.cli.build_parser is not None
    assert hp.cli.main is not None
    assert hp.metrics is not None
    assert hp.metrics.criticality is not None
    assert hp.metrics.criticality.report is not None
    assert hp.metrics.psd_slope is not None
    assert hp.metrics.dfa_exponent is not None
    assert hp.metrics.avalanche_metrics is not None
    assert hp.metrics.branching_ratio is not None
    assert hp.metrics.trajectory_summary is not None
    assert hp.metrics.power_spectral_density is not None
    assert hp.metrics.uncertainty_summary is not None
    assert hp.data is not None
    assert hp.data.RegimeSpec is not None
    assert hp.data.SyntheticEEGDataset is not None
    assert hp.data.default_regime_specs is not None
    assert hp.data.generate_synthetic_eeg is not None
    assert hp.data.save_synthetic_dataset is not None
    assert hp.data.load_synthetic_dataset is not None
    assert hp.nn is not None
    assert hp.nn.NeuralFSDE is not None
    assert hp.nn.GraphCoupledDynamics is not None
    assert hp.nn.caputo_residual is not None
    assert hp.nn.caputo_pinn_loss is not None
    assert hp.nn.ansatz_pinn_loss is not None
    assert hp.train is not None
    assert hp.train.Trainer is not None
    assert hp.train.adam is not None
    assert hp.train.sgd is not None
    assert hp.train.save_checkpoint is not None
    assert hp.train.load_checkpoint is not None
    assert hp.experimental is not None
    assert hp.brain is not None
    assert hp.brain.Connectome is not None
    assert hp.brain.random_modular is not None
    assert hp.brain.FractionalWilsonCowan is not None
    assert hp.brain.PhantomBrain is not None
    assert hp.brain.PhantomSimulationResult is not None
    assert hp.brain.NON_CLINICAL_DISCLAIMER is not None
    assert hp.observe is not None
    assert hp.observe.LinearLeadField is not None
    assert hp.observe.TwoStageSynapticFilter is not None
    assert hp.observe.AffineObservationMap is not None
    assert hp.observe.ObservationResult is not None
    assert hp.observe.run is not None
    assert hp.viz is not None
    assert hp.viz.PlotArtifact is not None
    assert hp.viz.plot_trajectory is not None
    assert hp.viz.plot_spectrum is not None
    assert hp.viz.plot_connectome is not None
    assert hp.viz.plot_posterior is not None
    assert hp.viz.plot_benchmark is not None


def test_placeholder_namespaces_are_importable() -> None:
    import hpfracc.brain
    import hpfracc.cli
    import hpfracc.data
    import hpfracc.metrics
    import hpfracc.nn
    import hpfracc.observe
    import hpfracc.prob
    import hpfracc.train
    import hpfracc.viz

    assert "NeuralFODE" in hpfracc.nn.__all__
    assert "NeuralFSDE" in hpfracc.nn.__all__
    assert "GraphCoupledDynamics" in hpfracc.nn.__all__
    assert "caputo_pinn_loss" in hpfracc.nn.__all__
    assert "Trainer" in hpfracc.train.__all__
    assert "grid_calibrate_scalar" in hpfracc.prob.__all__
    for name in (
        "fit_vi",
        "sample_hmc",
        "HMCSampler",
        "posterior_predictive_samples",
        "posterior_predictive_check",
        "simulation_based_calibration",
        "split_rhat",
        "effective_sample_size",
    ):
        assert name in hpfracc.prob.__all__
    assert hpfracc.brain.__all__ != []
    assert "FractionalWilsonCowan" in hpfracc.brain.__all__
    assert "PhantomBrain" in hpfracc.brain.__all__
    assert "random_modular" in hpfracc.brain.__all__
    assert "LinearLeadField" in hpfracc.observe.__all__
    assert "run" in hpfracc.observe.__all__
    assert hpfracc.metrics.__all__ != []
    for name in (
        "CriticalityReport",
        "MetricEstimate",
        "criticality",
        "psd_slope",
        "dfa_exponent",
        "avalanche_metrics",
        "branching_ratio",
        "trajectory_summary",
        "power_spectral_density",
        "uncertainty_summary",
    ):
        assert name in hpfracc.metrics.__all__
    assert hpfracc.data.__all__ != []
    for name in (
        "RegimeSpec",
        "SyntheticEEGDataset",
        "default_regime_specs",
        "generate_synthetic_eeg",
        "save_synthetic_dataset",
        "load_synthetic_dataset",
    ):
        assert name in hpfracc.data.__all__
    for name in (
        "PlotArtifact",
        "plot_benchmark",
        "plot_connectome",
        "plot_posterior",
        "plot_spectrum",
        "plot_trajectory",
    ):
        assert name in hpfracc.viz.__all__
    for name in ("build_parser", "main"):
        assert name in hpfracc.cli.__all__
