# User Manuals (LaTeX & PDF)

HPFRACC provides two standalone A4 handbooks written in **XeLaTeX** and built to
PDF so every equation, Mittag-Leffler integral, TikZ stability diagram, and
syntax-highlighted listing renders natively with publication typesetting:

- **[Biomedical & Bioengineering Researcher Manual (PDF)](pdf/HPFRACC_Biomedical_Researcher_Manual.pdf)** —
  conceptual intuition, synthetic experimental design, Wilson-Cowan / lead-field
  network workflows, spectral and criticality interpretation, Bayesian UQ, and
  non-clinical epistemic guardrails
  ([LaTeX source](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/guides/latex/HPFRACC_Biomedical_Researcher_Manual.tex)).
- **[Scientific Analyst & Computational Scientist Manual (PDF)](pdf/HPFRACC_Computational_Scientist_Manual.pdf)** —
  continuous/stochastic fractional mathematics, L1/GL/FFT/SOE error structure,
  graded-mesh moment cancellation and solver stability, JAX `jit`/`grad`/`vmap`
  and TF32/GPU engineering, SciML/VI/HMC internals, and validation contracts
  ([LaTeX source](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/guides/latex/HPFRACC_Computational_Scientist_Manual.tex)).

Both handbooks complement the [Quickstart](../quickstart/index.md), step-by-step
[Research Tutorials](../tutorials/index.md), [Mathematical Theory](../theory/operators.md),
[API Reference](../api/reference.md), and the
[Capability & Evidence Matrix](../validation/capabilities.md).

## Manual Comparison & Chapter Maps

| Handbook | Target Reader | Chapters Included | Key HPFRACC Namespaces |
| --- | --- | --- | --- |
| **[Biomedical & Bioengineering Researcher Manual (PDF)](pdf/HPFRACC_Biomedical_Researcher_Manual.pdf)** | Domain researchers, computational neuroscientists, bioengineers | 1. Why Fractional Dynamics? · 2. Setup, Provenance & Workflow · 3. Single-Compartment Relaxation · 4. Synthetic Multi-Region Brain Networks · 5. Regime Sweeps & Criticality Analysis · 6. Parameter Estimation, Identifiability & UQ · 7. Experimental Rigor & Reporting | `hp.solvers`, `hp.brain`, `hp.observe`, `hp.data`, `hp.metrics`, `hp.prob`, `hp.viz`, `hp.config` |
| **[Scientific Analyst & Computational Scientist Manual (PDF)](pdf/HPFRACC_Computational_Scientist_Manual.pdf)** | Numerical analysts, computational scientists, JAX/SciML engineers | 1. Continuous & Stochastic Foundations · 2. Operator Discretizations & Error Structure · 3. Fractional Solvers & Graded-Mesh Moments · 4. JAX Architecture, Autodiff & GPU Engineering · 5. Differentiable SciML & Bayesian Inference · 6. Verification Gates, Manifests & Extending HPFRACC | `hp.ops`, `hp.solvers`, `hp.nn`, `hp.train`, `hp.prob`, `hp.config`, `hp.cli` |

## Cross-Disciplinary Learning Path

To build integrated expertise across both domain modeling and numerical engineering,
work through the chapters in four stages:

1. **Conceptual Intuition & Synthetic Use Cases:** Read Chapters 1–4 of the
   [Biomedical Researcher Manual (PDF)](pdf/HPFRACC_Biomedical_Researcher_Manual.pdf)
   to build physical intuition for power-law memory (`0 < alpha < 1`),
   Mittag-Leffler decay, `hp.solvers.simulate`, Wilson-Cowan connectomes, and
   sensor-space mixing.
2. **Mathematical & Discretization Rigor:** Read Chapters 1–3 of the
   [Computational Scientist Manual (PDF)](pdf/HPFRACC_Computational_Scientist_Manual.pdf)
   to master Caputo vs. Riemann-Liouville operators (`hp.ops.caputo`), L1/GL/FFT/SOE
   error bounds, graded-mesh interval moments, and stability boundaries.
3. **Criticality Analysis, Bayesian UQ & Reporting:** Complete Chapters 5–7 of the
   [Biomedical Researcher Manual (PDF)](pdf/HPFRACC_Biomedical_Researcher_Manual.pdf)
   for synthetic regime design (`hp.data.generate_synthetic_eeg`), model-relative
   interpretation (`hp.metrics.criticality.report`), unconstrained inference, and
   provenance tracking (`hp.config.Provenance`).
4. **JAX Performance, SciML & Extending the Core:** Complete Chapters 4–6 of the
   [Computational Scientist Manual (PDF)](pdf/HPFRACC_Computational_Scientist_Manual.pdf)
   to understand TF32 `precision="highest"` guards, CPU/GPU crossovers,
   `hp.nn.NeuralFODE`, `hp.nn.caputo_pinn_loss`, `hp.train.Trainer`, `hp.prob.fit_vi`,
   `hp.prob.sample_hmc`, and repository validation gates.

## Building PDFs & Runnable Code Snippets

All code blocks inside both manuals are backed by tested external source files under
[`docs/guides/latex/snippets/`](https://github.com/drc-sciml-research-lab/hpfracc/tree/main/docs/guides/latex/snippets)
and styled with [`hpfracc_manual_common.sty`](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/docs/guides/latex/hpfracc_manual_common.sty).
To rebuild both PDFs locally with XeLaTeX and Pygments via
[`scripts/build_manual_pdfs.py`](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/scripts/build_manual_pdfs.py):

```bash
uv run --frozen python scripts/build_manual_pdfs.py
```

> **Research Software & Non-Clinical Scope Policy:** HPFRACC is research
> software only and is **not** clinical, diagnostic, or subject-specific
> decision software. Core operator and solver APIs are `Provisional`; SciML,
> Bayesian inference, neural-mass connectome, observation, synthetic dataset,
> and criticality layers remain `Experimental` under
> [Domain Model Guardrails](../developer/domain-model-guardrails.md).
