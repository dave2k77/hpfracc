# Phase B SciML Examples

Small runnable recovery workflows demonstrating `hp.nn` (`NeuralFSDE`,
Caputo PINN residual losses, `GraphCoupledDynamics`), `hp.train`
(`Trainer`, pure-JAX Adam, pickle-free `.npz` checkpoints), and `hp.prob`
(`fit_vi`, `sample_hmc`, `posterior_predictive_samples`,
`posterior_predictive_check`).

All examples remain research-software demonstrations only (no biological,
clinical, or diagnostic claims).

```bash
uv run python examples/sciml/train_neural_fsde.py
uv run python examples/sciml/pinn_caputo_recovery.py
uv run python examples/sciml/graph_coupled_fode.py
uv run python examples/sciml/probabilistic_vi_hmc.py
```
