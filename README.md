# HPFRACC

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25028960.svg)](https://doi.org/10.5281/zenodo.25028960)
[![PyPI](https://img.shields.io/pypi/v/hpfracc.svg)](https://pypi.org/project/hpfracc/)
[![Python](https://img.shields.io/pypi/pyversions/hpfracc.svg)](https://pypi.org/project/hpfracc/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/drc-sciml-research-lab/hpfracc/actions/workflows/ci.yml/badge.svg)](https://github.com/drc-sciml-research-lab/hpfracc/actions/workflows/ci.yml)
[![Pages](https://github.com/drc-sciml-research-lab/hpfracc/actions/workflows/pages.yml/badge.svg)](https://github.com/drc-sciml-research-lab/hpfracc/actions/workflows/pages.yml)
[![Publish to PyPI](https://github.com/drc-sciml-research-lab/hpfracc/actions/workflows/publish.yml/badge.svg)](https://github.com/drc-sciml-research-lab/hpfracc/actions/workflows/publish.yml)
[![Documentation](https://img.shields.io/badge/docs-drc--sciml--research--lab.github.io%2Fhpfracc-087e79)](https://drc-sciml-research-lab.github.io/hpfracc/)

HPFRACC is a research-support library for fractional calculus and fractional
dynamical systems in differentiable scientific computing.

The v0.1 release line prioritizes numerical correctness, numerical stability,
differentiability, and reproducibility before domain-specific phantom-brain or
brain-model workflows.

HPFRACC is research software only. It is not clinical, diagnostic, or
subject-specific decision software.

## Installation

Install the core package (`jax>=0.4.30` runtime only) from PyPI:

```bash
pip install hpfracc
hpfracc info
```

For Linux x86-64 NVIDIA CUDA 13 environments:

```bash
pip install "hpfracc[cuda13]"
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false hpfracc info
```

The CUDA extra installs GPU libraries; it does not install an NVIDIA driver.

## Scope

The `0.1.0` release targets:

- JAX-native Riemann-Liouville, Caputo, and Grunwald-Letnikov operators with
  uniform (`full`, `fft`, `short_memory`, `soe`) and nonuniform `t=` Caputo grids.
- Uniform explicit/implicit (`direct`/`stable` weights), nonuniform, and adaptive
  Caputo FDE solvers, plus experimental bounded-forcing quadrature.
- Experimental differentiable SciML models (`hp.nn`: `NeuralFODE`, `NeuralFSDE`,
  Caputo PINN residuals, `GraphCoupledDynamics`) and pure-JAX training (`hp.train`).
- Experimental JAX-native Bayesian inference (`hp.prob`: mean-field VI, multi-chain
  HMC, `split_rhat`/`effective_sample_size`, PPC, SBC, scalar-grid calibration,
  and additive-noise FSDE ensembles).
- Experimental non-clinical domain prototypes (`hp.brain`, `hp.observe`,
  `hp.metrics`, `hp.data`) and dependency-free SVG rendering (`hp.viz`).
- Reproducibility infrastructure (`hp.config`: `Provenance`, `ExperimentConfig`,
  `ExperimentManifest`) and CLI (`hp.cli` / `hpfracc`).
- CPU and single-accelerator execution.

## Current Surface

Active phase: Phase D

Latest tagged release: `0.1.0.post1` (2026-12-10).

Research release `0.1.0` graduates from pre-alpha and ships Phases A–D; see the
[current development state](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/developer/roadmap.md#current-development-state),
[v0.1.0 Report Bundle](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/validation/reports/v0.1.0/README.md),
[v0.1.0a2 Report Bundle](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/validation/reports/v0.1.0a2/README.md), and
[validation boundary](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/validation/status.md) for supported combinations
and ratified post-Phase A deferrals. Per-state orders are supported by uniform operators, not
the scalar-order solvers; nonuniform Caputo is scalar-order/full-history only.

The examples below start with the uniform full-history operator and explicit
fixed-step Caputo solver baseline:

```python
import jax.numpy as jnp
import hpfracc as hp

dt = 0.01
t = jnp.arange(101) * dt
x = t**2

dx = hp.ops.caputo(x, dt=dt, order=0.5)
```

Use `return_info=True` when validation or reporting code needs method metadata:

```python
result = hp.ops.caputo(x, dt=dt, order=0.5, return_info=True)
print(result.operator_info.to_dict())
```

```python
def f(t, state, params, *, rng_key=None, inputs=None):
    return params["rate"] * state

solver = hp.solvers.PredictorCorrector(dt=dt, order=0.7)
solution = hp.solvers.simulate(
    model=f,
    ts=t,
    solver=solver,
    initial_state=jnp.asarray(1.0),
    params={"rate": jnp.asarray(-0.8)},
)
```

The experimental differentiable model layer wraps solver-backed dynamics with
explicit parameter pytrees:

```python
model = hp.nn.NeuralFODE(dynamics=f, solver=solver)
loss = hp.nn.trajectory_mse(
    model,
    ts=t,
    initial_state=jnp.asarray(1.0),
    params={"rate": jnp.asarray(-0.8)},
    target=solution.latent_state,
)
```

The experimental probabilistic layer supports scalar-grid calibration, VI, HMC,
and posterior predictive summaries:

```python
calibration = hp.prob.grid_calibrate_scalar(
    model,
    ts=t,
    initial_state=jnp.asarray(1.0),
    observations=solution.latent_state,
    parameter_name="rate",
    parameter_grid=jnp.linspace(-1.2, -0.2, 11),
    noise_scale=0.05,
)
```

## Documentation & User Manuals

Full documentation website: **[https://drc-sciml-research-lab.github.io/hpfracc/](https://drc-sciml-research-lab.github.io/hpfracc/)**

- [User Manuals Overview](https://drc-sciml-research-lab.github.io/hpfracc/guides/) (compiled exclusively via XeLaTeX to PDF from LaTeX sources in [`docs/guides/latex/`](https://github.com/drc-sciml-research-lab/hpfracc/tree/main/docs/guides/latex)):
  - [Biomedical & Bioengineering Researcher Manual (PDF)](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/guides/pdf/HPFRACC_Biomedical_Researcher_Manual.pdf)
    ([LaTeX source](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/guides/latex/HPFRACC_Biomedical_Researcher_Manual.tex)) —
    conceptual intuition, experimental design, synthetic Wilson-Cowan / lead-field networks, criticality/spectral interpretation, Bayesian UQ, and non-clinical guardrails.
  - [Scientific Analyst & Computational Scientist Manual (PDF)](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/guides/pdf/HPFRACC_Computational_Scientist_Manual.pdf)
    ([LaTeX source](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/guides/latex/HPFRACC_Computational_Scientist_Manual.tex)) —
    continuous/stochastic mathematics, L1/GL/FFT/SOE error structure, graded-mesh cancellation & solver stability, JAX/TF32/GPU engineering, SciML/VI/HMC internals, and validation contracts.
- [Research Tutorials](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/tutorials/index.md) and [API Reference](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/api/reference.md).

### Research Project Walkthroughs (LaTeX -> PDF)

- [Research Projects Overview](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/index.md) (compiled via XeLaTeX to PDF with runnable reference solutions in [`docs/projects/latex/solutions/`](https://github.com/drc-sciml-research-lab/hpfracc/tree/main/docs/projects/latex/solutions)):
  - [Project 01: Anomalous Subdiffusive Network Flow (PDF)](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/pdf/HPFRACC_Project_01_Anomalous_Network_Flow.pdf) ([Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_01_anomalous_network_flow.py))
  - [Project 02: Lead-Field Bias in EEG Criticality (PDF)](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/pdf/HPFRACC_Project_02_LeadField_Criticality_Bias.pdf) ([Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_02_leadfield_criticality_bias.py))
  - [Project 03: Graded Meshes, Stiff Solvers & History Compression (PDF)](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/pdf/HPFRACC_Project_03_Graded_Mesh_History_Compression.pdf) ([Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_03_graded_mesh_history_compression.py))
  - [Project 04: Hybrid Neural FODE/FSDE vs. Caputo fPINNs (PDF)](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/pdf/HPFRACC_Project_04_SciML_Neural_FODE_fPINN.pdf) ([Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_04_sciml_neural_fode_fpinn.py))
  - [Project 05: Bayesian Identifiability, Unconstrained HMC & SBC (PDF)](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/pdf/HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.pdf) ([Solution](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/projects/latex/solutions/project_05_bayesian_identifiability_hmc_sbc.py))

## Development Environment

From a source checkout, use the project `uv` environment:

```bash
uv sync --locked --extra dev
```

The lockfile is committed so release-readiness checks can run from a reproducible
development environment.

Ruff is included in the dev extra. CI uses the lockfile for its Python 3.11–3.13
CPU checks, lint, and strict docs. See
[CONTRIBUTING.md](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/CONTRIBUTING.md) for
the matching local workflow.

For an optional NVIDIA CUDA 13 development environment on Linux x86-64, use a
separate environment and explicitly select both extras when running commands:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/hpfracc/venv-cuda13"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
uv sync --locked --extra dev --extra cuda13 --python 3.13
JAX_PLATFORMS=cuda,cpu uv run --frozen --extra dev --extra cuda13 python -c 'import jax; print(jax.devices())'
```

`JAX_PLATFORMS=cuda,cpu` requires CUDA and retains CPU for JAX debug callbacks.
Unset `UV_PROJECT_ENVIRONMENT` to return to the default project environment. A sync or
run without the CUDA extra may remove GPU packages from the selected environment.

## Validation

Run the test suite:

```bash
uv run --frozen python -m pytest
```

Run the aggregate validation summary:

```bash
uv run --frozen python -m benchmarks.numerical.validation_summary --check
```

Run detailed operator and solver validation reports:

```bash
uv run python -m benchmarks.numerical.operator_validation.report
uv run python -m benchmarks.numerical.solver_validation.report
```

Run the lightweight operator scaling smoke benchmark:

```bash
uv run python -m benchmarks.numerical.operator_scaling
```

Run the CPU-oriented baseline benchmark:

```bash
uv run python -m benchmarks.numerical.baseline
```

Build the documentation:

```bash
uv run --frozen mkdocs build --strict
```

See [validation status](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/validation/status.md)
for the current v0.1 validation boundary and
[release checklist](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/developer/release-checklist.md)
for the release candidate checklist. The
[capability/evidence matrix](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/validation/capabilities.md)
maps supported grid/order/history combinations to their tests and remaining gaps.

## Citation

If you use HPFRACC in published research, cite the software via
[CITATION.cff](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/CITATION.cff) or
Concept DOI `10.5281/zenodo.25028960` (`https://doi.org/10.5281/zenodo.25028960`).

## Research Use

HPFRACC is research software. It is not clinical software, is not validated for
diagnosis or treatment, and should not be used as a substitute for empirical
biomedical assessment.

See [RESEARCH_USAGE.md](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/RESEARCH_USAGE.md)
for the project research-use policy.
