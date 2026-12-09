# Phase B SciML Examples

Small runnable recovery workflows demonstrating `hp.nn` (`NeuralFSDE`,
Caputo PINN residual losses, `GraphCoupledDynamics`) and `hp.train`
(`Trainer`, pure-JAX Adam, pickle-free `.npz` checkpoints).

All examples remain research-software demonstrations only (no biological,
clinical, or diagnostic claims).

```bash
uv run python examples/sciml/train_neural_fsde.py
uv run python examples/sciml/pinn_caputo_recovery.py
uv run python examples/sciml/graph_coupled_fode.py
```
