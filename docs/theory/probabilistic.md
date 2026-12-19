# Probabilistic Workflows

HPFRACC v0.1 includes an experimental probabilistic layer for small,
reproducible research workflows after the deterministic solver and model layers
are validated.

## Experimental Stochastic Simulation

`hp.prob.simulate_stochastic` provides an additive-noise stochastic extension of
the full-history Caputo predictor-corrector solver:

```python
result = hp.prob.simulate_stochastic(
    model=f,
    diffusion=g,
    ts=ts,
    solver=solver,
    initial_state=y0,
    params=params,
    rng_key=key,
)
```

for `D_C^alpha y(t) = f(t, y) + g(t, y) xi(t)` with Gaussian white noise `xi`.
The diffusion callable uses the same signature as deterministic dynamics:

```python
g(t, state, params, *, rng_key=None, inputs=None)
```

In integral form the stochastic term is the Riemann-Liouville fractional
integral of the noise. It is discretised as a fractional Euler-Maruyama step in
which each Brownian increment is weighted by the exact per-interval kernel
variance

$$
w_{j,n} = \int_{t_j}^{t_{j+1}} (t_n - s)^{2\alpha - 2}\,ds
$$

so that the simulated variance matches the analytic variance of the linear
additive FSDE,

$$
\operatorname{Var}(y(t)) = \sigma^2 \int_0^t \bigl[\tau^{\alpha - 1} E_{\alpha,\alpha}(\lambda \tau^\alpha)\bigr]^2\,d\tau.
$$

The solver is restricted to `alpha > 1/2`: for `alpha <= 1/2` the stochastic
fractional integral of white noise is singular and the variance integral
diverges, so `simulate_stochastic` raises `ValueError` there.

This surface remains experimental. It requires `PredictorCorrector` with
`weight_evaluation="direct"`, preserves `float32` trajectories even when x64 is
enabled, and supports tracer-safe gradients with respect to `alpha > 1/2`. The
step shares per-interval normal increments between drift and diffusion, inducing
an `O(h^(2*alpha-1))` drift-coupled variance bias (`solver_info.warnings` and
`diagnostics["weight_evaluation"] = "direct"` record this boundary). The
variance match is validated for the linear additive case; general nonlinear
drift and state-dependent (multiplicative) diffusion are not yet validated
beyond reproducibility and mean behaviour.

`hp.prob.simulate_stochastic_ensemble` vectorizes `simulate_stochastic` across
`n_trajectories` split PRNG keys via `jax.vmap` with leading time axis
`(time, n_trajectories, ...)`, preserving `float32` inputs and identical single-
trajectory marginal distributions.

## Calibration

`hp.prob.grid_calibrate_scalar` evaluates a scalar parameter grid under an
independent Gaussian observation model via `jax.vmap` across `parameter_grid`.
It returns log likelihoods, normalized posterior weights, and the best grid
value.

`hp.prob.posterior_predictive` evaluates trajectories over a scalar parameter
grid via `jax.vmap` and returns trajectory samples, a posterior-weighted mean,
and posterior-weighted credible intervals. The intervals are quantiles of the
discrete grid-weighted predictive distribution via `hp.prob.weighted_quantile`,
so reweighting the grid changes the band; a near-degenerate posterior collapses
the band onto the dominant trajectory.

## Assumptions

- Observational errors are independent Gaussian errors with a user-supplied
  positive `noise_scale`.
- Calibration currently targets scalar grid searches; host-orchestrated
  `grid_calibrate_scalar` and `posterior_predictive` wrappers trace their inner
  `jax.vmap` per call (`~249–326 ms` host+compile vs. `~0.9–2.2 ms` steady-state
  compiled `jax.vmap` solver/ensemble kernels).
- Posterior predictive intervals are quantiles of the discrete grid-weighted
  predictive distribution, not unweighted grid quantiles. Because that
  distribution is discrete, the bands are step-valued between grid points rather
  than smoothly interpolated.
- `hp.prob.gaussian_log_likelihood` enforces shape equality and accepts
  differentiable scalar `noise_scale`; `hp.prob.posterior_predictive` normalizes
  positive linear weights directly and rejects negative, all-zero, or
  non-finite weights.
- Both `CalibrationResult` and `PosteriorPredictiveResult` attach `Provenance`
  metadata and provide JSON-compatible `to_dict()` exports.
- The post-alpha roadmap keeps probabilistic inference JAX-native and
  NumPyro-free.

## Variational Inference, HMC, and Validation

`hp.prob` also provides experimental JAX-native inference and calibration
validation tools over real numeric parameter pytrees (preserving `float32`
parameter dtypes under `JAX_ENABLE_X64=1` and returning frozen result objects
with `Provenance` and JSON `to_dict()` exports):

- **Mean-field Gaussian VI (`hp.prob.fit_vi`, `hp.prob.sample_vi`)**: optimizes
  diagonal variational parameters `(loc, log_scale)` using `hp.train.Trainer`
  with exact analytic entropy and antithetic Monte Carlo normal variates when
  `n_mc_samples` is even. Because the variational family is factorized across
  parameters, posterior means track Gaussian modes while posterior standard
  deviations recover `1 / sqrt(diag(Lambda_post))` rather than correlated
  marginal variances.
- **Hamiltonian Monte Carlo (`hp.prob.HMCSampler`, `hp.prob.sample_hmc`)**:
  uses velocity-Verlet leapfrog integration in `jax.lax.scan`, optional
  Nesterov dual-averaging step-size adaptation during warmup (frozen before
  post-warmup sampling to preserve detailed balance), divergence rejection on
  non-finite proposals or extreme energy errors, `jax.vmap` multi-chain execution,
  and instance-local compiled kernel caching (`has_context=True`). Chain
  convergence is summarized via `hp.prob.split_rhat`, FFT + Geyer monotone
  initial-positive-sequence `hp.prob.effective_sample_size`, and
  `hp.prob.flatten_chains`.
- **Posterior predictive checks and SBC (`hp.prob.posterior_predictive_samples`,
  `hp.prob.posterior_predictive_check`,
  `hp.prob.simulation_based_calibration`)**: evaluates predictive trajectories
  from posterior parameter samples (with optional stochastic rollout and
  observation noise), summarizes empirical interval coverage and RMSE, and
  checks rank uniformity against exact discrete-uniform bin counts with
  pure-JAX chi-squared p-values, ECDF deviation, and rank-mean z-scores.

### Current Inference Limitations

- Mean-field VI assumes independent Gaussian marginals and underestimates
  marginal variance under strong posterior correlations.
- Fixed-step-size HMC assumes smooth, unconstrained (or explicitly
  reparameterized) real parameter spaces; constrained parameters or strongly
  multiscale geometries should be unconstrained via smooth bijections in the
  user's log-posterior.
- All Phase B probabilistic and calibration validation remains experimental and
  scoped to the tested conjugate Normal-Normal and synthetic FODE/FSDE cases.

## Controlled Caputo–Lévy Volterra FSDEs, SOE Resolvent & BlackJAX (v0.2.0 M1)

> **Release status:** Unreleased `v0.2.0` Milestone 1 additions on `main`
> (`Experimental` tier; not included in tagged `0.1.0.post1`).

To separate fractional memory from heavy-tailed innovation laws, the
controlled Volterra engine uses unambiguous semantic names:

- `order` ($\beta \in (0, 1]$): Caputo fractional derivative order;
- `tail_index` ($\alpha \in (1, 2]$): symmetric $\alpha$-stable Lévy tail index;
- `df`: Student-$t$ degrees of freedom.

### Kernel Integrability and Admissibility

Local integrability of the resolvent kernel $t^{\beta - 1}$ in $L^\alpha(0, T)$
holds if and only if:

$$
\beta > 1 - \frac{1}{\alpha},
$$

reducing to $\beta > 1/2$ in the finite-variance Gaussian class ($\alpha = 2$).
`hp.prob.validate_fractional_levy_admissibility` enforces this eagerly on
concrete values while permitting tracer passthrough under `jax.jit`/`jax.grad`.

### Smooth-Basis Schedules & Innovations

- `hp.prob.SmoothBasisSchedule` parameterizes strictly positive schedules
  $s(t) = \exp\!\bigl(\gamma_0 + \sum_{k=1}^K \gamma_k B_k(u)\bigr)$ over
  normalized time $u \in [0, 1]$ with cosine or Legendre basis functions
  (omitting the redundant constant mode so $\gamma_0$ sets the initial log
  baseline).
- `hp.prob.sample_symmetric_alpha_stable` implements the
  Chambers–Mallows–Stuck (1976) representation with characteristic function
  $\phi(u) = \exp(-|\sigma u|^\alpha)$ smoothly across $\alpha = 2$.
- `hp.prob.sample_student_t` draws pure-JAX Student-$t$ variates with optional
  unit-variance scaling when `df > 2`.
- `hp.prob.InnovationSpec` declaratively specifies `"gaussian"`,
  `"alpha_stable"`, or `"student_t"` innovation laws.

### Dual Solvers & Audited SOE Resolvent

- `hp.prob.simulate_volterra_fsde`: exact $O(N^2)$ full-history Grünwald–Letnikov
  / Caputo–Lévy reference solver supporting time-varying damping $\lambda(t)$
  and forcing $\sigma(t)$.
- `hp.prob.fit_soe_resolvent` & `hp.prob.soe_resolvent_lalpha_error`: constructs
  a log-midpoint sum-of-exponentials approximation (`SOEResolvent`) to the
  Mittag-Leffler resolvent kernel $g_{\beta,\lambda}(t)$
  (`resolvent_kernel_reference`) and audits approximation error in **both**
  $L^1(0, T)$ and $L^\alpha(0, T)$ (`SOEErrorReport`).
- `hp.prob.simulate_soe_resolvent_fsde`: $O(NK)$ exponential-Euler solver
  advancing the recursive SOE modes in `jax.lax.scan`.

### Optional BlackJAX Adapter

- `hp.prob.as_blackjax_logdensity` wraps any scalar JAX log-probability callable
  into a `logdensity_fn` coercing `NaN`/`+inf` to `-inf`. It refuses
  `tail_index < 2` unless `allow_infinite_variance=True` is passed explicitly.
- `hp.prob.sample_blackjax_nuts` lazily imports the optional `blackjax`
  package, runs windowed-adapted NUTS across `jax.vmap` chains, and returns the
  shared `MCMCResult` with `split_rhat` and `effective_sample_size`.
