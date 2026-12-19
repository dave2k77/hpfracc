# Differentiability, JIT, and Precision Contract

HPFRACC is designed for differentiable scientific computing in JAX, with clear
boundaries between validated sensitivities, experimental paths, and
compile-time vs. eager checks. For exact test cases and raw errors, consult
[Validation Status](validation/status.md) and the
[Capability & Evidence Matrix](validation/capabilities.md).

## Differentiability Matrix

| Path | Differentiable wrt | Status & Notes |
| --- | --- | --- |
| Uniform `caputo`, `riemann_liouville`, `grunwald_letnikov` (`full`, `fft`, `short_memory`) | Input signal `x`, scalar or per-state `order` | Finite-difference checked in selected CPU/CUDA cases (`test_alpha_gradients.py`, `test_vector_orders.py`, `test_fft_order_gradients.py`) |
| Uniform operators (`soe`, `soe_fit="scaled_tail"`) | Input signal `x`, scalar `order` | Static concrete `order` folds candidate fitting at compile time; dynamic order gradients checked in `test_soe_recursive.py` (`soe_tol` requires concrete scalar order) |
| Nonuniform `caputo(x, t=nodes, order=...)` | Input signal `x`, scalar `order` | Full history only; stable interval moments keep branches finite for autodiff |
| `PredictorCorrector` / `ImplicitPredictorCorrector` | `initial_state`, `params`, scalar `order` | Bounded `jax.lax.scan` autodiff graph; `weight_evaluation="direct"` or `"stable"`; implicit residual diagnostics are excluded from differentiation |
| `NonUniformPredictorCorrector` | `initial_state`, `params`, scalar `order` | Explicit PECE on supplied strictly increasing nodes |
| `AdaptivePredictorCorrector` / `AdaptiveForcingQuadrature` | `initial_state`, `params`, scalar `order` (frozen mesh) | Discretize-then-optimize: controller decisions and accept/reject topology are **not** differentiated; failure-path gradients are not guaranteed |
| `hp.prob.simulate_stochastic` / `simulate_stochastic_ensemble` | `initial_state`, `params`, scalar `order > 0.5` | `weight_evaluation="direct"` only; tracer-safe gradients validated for linear additive case |
| `hp.prob.sample_symmetric_alpha_stable` | `tail_index` in $(1, 2]$, `scale` | Smooth CMS formula across the Gaussian boundary $\alpha = 2$ |
| `hp.prob.fit_vi`, `hp.prob.HMCSampler`, `hp.nn.*` | Parameter pytrees | Experimental; validated on selected closed-form and synthetic FODE/FSDE cases |

All operators use a NaN-safe power implementation and `jax.scipy.special.gamma`
(or differentiable reciprocal-Gamma series in uniform deterministic solvers) so
autodiff does not produce `0 * inf` NaNs at zero lag weights.

## `jax.jit` Execution & Validation Boundary

1. **Return arrays and numeric diagnostics from compiled functions, not full
   result dataclasses.** `SimulationResult`, `OperatorResult`, and `SolverInfo`
   are frozen dataclasses, not registered JAX pytrees:

   ```python
   @jax.jit
   def run_checked(params):
       res = hp.solvers.simulate(
           model=f,
           ts=ts,
           solver=adaptive_solver,
           initial_state=y0,
           params=params,
       )
       diag = res.solver_info.diagnostics
       return res.latent_state, diag["valid_mask"], diag["success"]
   ```

2. **Concrete value validation is eager-only.** Shape checks run during tracing,
   but value-dependent checks (such as strict grid monotonicity, finiteness, or
   `0 < order < 1` bounds) require concrete arrays and are skipped for JAX
   tracers. Validate inputs outside `jax.jit` when passing dynamic arguments.
3. **Eager warning strings vs. JIT flags.** Solver diagnostics such as
   `newton_converged`, `newton_scaled_residuals`, `success`, `valid_mask`,
   `nonfinite_detected`, and `step_size_underflow` stay fixed-shape JAX arrays
   inside `jax.jit`; human-readable warning lists are populated eagerly.
   Non-finite implicit residuals serialize as `None` (JSON `null`) eagerly and
   `+inf` inside `jax.jit`.

## Numerical Precision & TF32 Guards

On NVIDIA Ampere and Blackwell GPUs, XLA defaults can truncate `float32` matrix
multiplications to TensorFloat-32 (TF32), introducing errors around
$10^{-3}$–$10^{-2}$. Every dense operator history contraction, SOE matrix
product, `GraphCoupledDynamics` product, and `FractionalWilsonCowan` product in
HPFRACC explicitly sets `precision="highest"`.

For uniform deterministic solvers:

- `weight_evaluation="direct"` (default) uses cancellation-safe `expm1`/`log1p`
  and positive binomial series (`NUM-004`).
- `weight_evaluation="stable"` (opt-in) evaluates the same full-history
  coefficients through stable interval-moment series (`NUM-005` weighted
  reduction).
- See [Stable Uniform Weights](validation/uniform-weights.md) and
  [Scientific Acceptance](validation/scientific-acceptance.md) for measured
  CPU/CUDA `float32`/`float64` comparisons.

## CPU vs. GPU Crossover Guidance

Based on the measured `float32` JIT median benchmarks in
[Capability Matrix](validation/capabilities.md#executable-gates-versus-measurement-audits)
(AMD Ryzen AI 7 350 CPU vs. NVIDIA GeForce RTX 5070 Laptop GPU):

- **Prefer CPU** for single trajectories (`D = 1`, `n <= 257`), sequential SOE
  scans, and small scalar ODE VI/HMC loops where kernel launch overhead
  dominates.
- **Prefer GPU** for wide FFT batches (`caputo_fft` at `8192 x 256`, `~50.8x`
  speedup), chunked parallel SOE scans (`soe_scan="parallel"`, `~8.3x` at
  `8192 x 256`), batched `jax.vmap` solvers (`~30.6x–64.1x`), and stochastic
  ensembles (`~3.1x`).
- Remember that cuBLAS-backed CUDA paths (`full`, `soe`) reserve roughly
  `128–136 MiB` of workspace pool, whereas `fft` and `short_memory` peak under
  `0.30 MiB` at `2048 x 4`.
