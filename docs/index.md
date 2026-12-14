# HPFRACC

HPFRACC is a research-support library for fractional calculus and fractional
dynamical systems in differentiable scientific computing.

The v0.1 release line focuses on a validated JAX-native numerical core alongside
experimental SciML, Bayesian inference, phantom-brain, and reproducibility workflows.

HPFRACC is research software only. It is not clinical, diagnostic, or
subject-specific decision software.

## Current Development Focus

Active phase: Phase D

Latest tagged release: `0.1.0.post1` (2026-12-10).

Phases 0-6 delivered the original alpha baseline, `0.1.0a1`–`0.1.0a2` closed
Phase A on the reviewed precision, GPU/parallel SOE, diagnostic, and reporting
scope ([v0.1.0a2 Report Bundle](validation/reports/v0.1.0a2/README.md)), and
research release `0.1.0` delivers Phases B–D reproducibility, benchmark, CLI,
visualization, and experimental modeling layers documented in the
[v0.1.0 Report Bundle](validation/reports/v0.1.0/README.md).

- The [roadmap](developer/roadmap.md#current-development-state) separates released
  capabilities, unreleased changes, and remaining Phase A gates.
- The [validation status](validation/status.md) defines case-specific evidence
  and limitations; a passing check is not a universal accuracy guarantee.
- The [API contract](api/contract.md) and [API reference](api/reference.md)
  record supported interfaces and stability tiers. Numerical validation does
  not make the experimental layers stable.
- Persona-driven handbooks are compiled via XeLaTeX as downloadable PDFs on the
  [user manuals overview](guides/index.md)
  ([Biomedical Researcher Manual (PDF)](guides/pdf/HPFRACC_Biomedical_Researcher_Manual.pdf)
  and
  [Computational Scientist Manual (PDF)](guides/pdf/HPFRACC_Computational_Scientist_Manual.pdf)).
- Five portfolio- and thesis-grade [research project walkthroughs](projects/index.md)
  with annotated reference solutions are built via XeLaTeX to PDF
  ([Project 01](projects/pdf/HPFRACC_Project_01_Anomalous_Network_Flow.pdf),
  [Project 02](projects/pdf/HPFRACC_Project_02_LeadField_Criticality_Bias.pdf),
  [Project 03](projects/pdf/HPFRACC_Project_03_Graded_Mesh_History_Compression.pdf),
  [Project 04](projects/pdf/HPFRACC_Project_04_SciML_Neural_FODE_fPINN.pdf),
  [Project 05](projects/pdf/HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.pdf)).
- Step-by-step workflows are in the [research tutorials](tutorials/index.md).
- The [release checklist](developer/release-checklist.md) is a candidate template,
  not an executed release record. Runtime provenance can be captured with
  `hp.config.current_provenance()` and must identify the source used.

Neural mass, neural field, EEG, and phantom-brain workflows are experimental
Phase C prototypes only and remain strictly non-clinical research software,
not validated biological or diagnostic capabilities.
