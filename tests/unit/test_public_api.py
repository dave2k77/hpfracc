from __future__ import annotations

import hpfracc as hp


def test_public_namespaces_are_exported() -> None:
    assert hp.__version__ == "0.1.0a2"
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
    assert hp.config is not None
    assert hp.metrics is not None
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
    assert hp.observe.ObservationResult is not None
    assert hp.observe.run is not None


def test_placeholder_namespaces_are_importable() -> None:
    import hpfracc.brain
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
    assert hpfracc.metrics.__all__ == []
    assert hpfracc.data.__all__ == []
    assert hpfracc.viz.__all__ == []
