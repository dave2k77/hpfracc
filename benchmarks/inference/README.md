# Inference Benchmark Suite

Repeatable accuracy, convergence, throughput, and memory checks for the
experimental JAX-native probabilistic inference stack (`hp.prob`):

1. **Variational Inference (`vi_linear_fode`)**: mean-field Gaussian VI via
   `hp.prob.fit_vi` on a linear Caputo `NeuralFODE`.
2. **HMC + Posterior Predictive Checks (`hmc_linear_fode`)**: warm-started
   multi-chain `hp.prob.sample_hmc`, `split_rhat`, `effective_sample_size`,
   `posterior_predictive_samples`, and `posterior_predictive_check`.
3. **Simulation-Based Calibration (`sbc_conjugate_normal`)**: closed-form
   Normal-Normal conjugate check via `HMCSampler(..., has_context=True)` and
   `hp.prob.simulation_based_calibration`.

Run:

```bash
uv run --frozen python -m benchmarks.inference.suite --check
uv run --frozen python -m benchmarks.inference.suite --check --json
```
