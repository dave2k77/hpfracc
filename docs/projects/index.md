# Research Project Walkthroughs (LaTeX & PDF)

HPFRACC includes five portfolio- and PhD-thesis-oriented research project
walkthroughs authored exclusively in **XeLaTeX → PDF**, each paired with a
clean, annotated, runnable pure-HPFRACC+JAX reference solution under
[`docs/projects/latex/solutions/`](https://github.com/drc-sciml-research-lab/hpfracc/tree/main/docs/projects/latex/solutions).

These projects build directly on the [User Manuals](../guides/index.md),
[Research Tutorials](../tutorials/index.md), and the
[Capability & Evidence Matrix](../validation/capabilities.md).

## Project Curriculum & Comparison Matrix

| Project | Domain / Focus | PhD / Paper Angle | Key HPFRACC APIs | Walkthrough PDF & Solution |
| --- | --- | --- | --- | --- |
| **01. Anomalous Network Flow** | Computational Neural Dynamics | Validates spectral $E_\alpha$ graph diffusion & maps $\alpha$-modulated connectome wave propagation | `hp.brain.random_modular`, `hp.brain.FractionalWilsonCowan`, `hp.nn.GraphCoupledDynamics`, `hp.solvers.NonUniformPredictorCorrector` | [Project 01 PDF](pdf/HPFRACC_Project_01_Anomalous_Network_Flow.pdf) · [Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_01_anomalous_network_flow.py) |
| **02. Lead-Field Criticality Bias** | Biomedical Signal Physics | Audits $1/f$ slope, DFA, avalanche & branching-ratio distortions under contrasting lead-field conditioning | `hp.brain.PhantomBrain`, `hp.observe.LinearLeadField`, `hp.data.generate_synthetic_eeg`, `hp.metrics.criticality.report`, `hp.viz.plot_spectrum` | [Project 02 PDF](pdf/HPFRACC_Project_02_LeadField_Criticality_Bias.pdf) · [Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_02_leadfield_criticality_bias.py) |
| **03. Graded Meshes & Compression** | Scientific Computing & Numerical Analysis | Proves Stynes graded order $2-\alpha$, explicit blowup vs. implicit AD parity, and $O(N^2) \to O(N)$ FFT/SOE speedups | `hp.ops.caputo`, `hp.ops.select_soe_poles`, `hp.solvers.PredictorCorrector`, `hp.solvers.ImplicitPredictorCorrector`, `hp.solvers.AdaptivePredictorCorrector` | [Project 03 PDF](pdf/HPFRACC_Project_03_Graded_Mesh_History_Compression.pdf) · [Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_03_graded_mesh_history_compression.py) |
| **04. Neural FODE/FSDE vs. fPINN** | Scientific Machine Learning | Contrasts grey-box `NeuralFODE` & `NeuralFSDE` moment fits against solver-free Caputo ansatz fPINNs in extrapolation | `hp.nn.NeuralFODE`, `hp.nn.NeuralFSDE`, `hp.nn.ansatz_pinn_loss`, `hp.train.Trainer` | [Project 04 PDF](pdf/HPFRACC_Project_04_SciML_Neural_FODE_fPINN.pdf) · [Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_04_sciml_neural_fode_fpinn.py) |
| **05. Bayesian HMC & SBC** | Inverse Problems & UQ | Diagnoses joint $(\alpha,\lambda)$ collinearity, VI variance shrinkage, $90\%$ PPC, $24$-rep SBC, and SHA-256 manifests | `hp.prob.fit_vi`, `hp.prob.sample_hmc`, `hp.prob.HMCSampler`, `hp.prob.simulation_based_calibration`, `hp.config.run_experiment`, `hp.config.verify_manifest`, `hp.viz.plot_connectome` | [Project 05 PDF](pdf/HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.pdf) · [Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_05_bayesian_identifiability_hmc_sbc.py) |

## Recommended Research Progression

1. **Numerical Foundations First:** Start with **Project 03** to see why graded
   meshes, `ImplicitPredictorCorrector`, FFT/`scaled_tail` SOE history, and
   `valid_mask` prefix slicing govern accuracy before building larger models.
2. **Spatial & Forward Modeling:** Complete **Project 01** (network propagation)
   followed by **Project 02** (volume-conduction confound audits).
3. **Inverse Modeling, SciML & UQ:** Pair **Project 04** (`NeuralFODE` / `fPINN`
   generalization) with **Project 05** (experiment design, HMC, PPC, and SBC).

## Running Solutions & Rebuilding PDFs

Every reference script uses only `hpfracc`, `jax`, and Python standard library
modules and writes artifacts inside a temporary directory unless `--output-dir` is passed:

```bash
uv run --frozen python docs/projects/latex/solutions/project_01_anomalous_network_flow.py
uv run --frozen python scripts/build_project_pdfs.py
```

The shared XeLaTeX styling lives in
[`hpfracc_project_common.sty`](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/hpfracc_project_common.sty)
and the PDF compiler is [`scripts/build_project_pdfs.py`](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/scripts/build_project_pdfs.py).

> **Research Software & Non-Clinical Scope Policy:** HPFRACC is research
> software only and is **not** clinical, diagnostic, or subject-specific
> decision software. Core operator/solver APIs carry `Provisional` stability;
> neural, probabilistic, connectome, observation, dataset, criticality, and
> visualization modules remain `Experimental` and strictly model- and
> measurement-relative under [Domain Model Guardrails](../developer/domain-model-guardrails.md).
