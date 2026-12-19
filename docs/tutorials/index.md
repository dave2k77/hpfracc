# Research Cookbooks and Tutorials

HPFRACC is research software for fractional calculus and fractional dynamical
systems. These step-by-step cookbooks demonstrate complete workflows using the
repository `uv` environment (`uv sync --locked --extra dev`):

1. **[Fractional Operators and Solvers](fractional_operators_and_solvers.md)** —
   Choosing uniform (`full`, `fft`, `short_memory`, `scaled_tail` SOE) vs.
   nonuniform operators, explicit/implicit/adaptive Caputo solvers,
   `weight_evaluation="stable"`, `float32`/`float64` precision, and CPU vs. GPU
   crossover behavior.
2. **[SciML and JAX-Native Bayesian Inference](sciml_and_bayesian_inference.md)** —
   Differentiable `NeuralFODE` / `NeuralFSDE`, Caputo PINN residual training
   with `hp.train.Trainer`, warm-started `fit_vi` -> `sample_hmc` calibration,
   posterior predictive checks, and Simulation-Based Calibration (SBC).
3. **[Phantom-Brain Simulation, Criticality Metrics, and Reproducibility](phantom_brain_and_reproducibility.md)** —
   Composing synthetic `Connectome`, `FractionalWilsonCowan`, and
   `LinearLeadField` models, inspecting `criticality.report` outputs,
   rendering SVG artifacts with `hp.viz`, and locking workflows with
   `ExperimentConfig` / `ExperimentManifest` and `hp.cli`.
4. **[Controlled Volterra–Lévy FSDEs, Synaptic Filters & BlackJAX](controlled_volterra_and_synaptic_filters.md)** —
   *(Unreleased v0.2.0 Milestone 1 on `main`, Experimental)* Smooth-basis
   damping/forcing schedules, symmetric $\alpha$-stable Lévy and Student-$t$
   innovations, $L^\alpha$ kernel admissibility, $O(N^2)$ vs. $O(NK)$ SOE
   resolvent simulation, held-input two-stage synaptic filtering, and the
   optional lazy BlackJAX adapter.

For standalone A4 **XeLaTeX PDF handbooks** and **5 thesis-grade research
project walkthroughs**, visit [User Manuals (PDF)](../guides/index.md) and
[Research Projects (PDF)](../projects/index.md).

> **Non-Clinical Research Policy:** Domain-layer tutorials simulate strictly
> synthetic toy networks under [Domain Model Guardrails](../developer/domain-model-guardrails.md).
> Outputs do not constitute biological, clinical, or diagnostic evidence.
