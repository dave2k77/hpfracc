# Criticality, Spectral, and Uncertainty Metrics

HPFRACC's `hp.metrics` and `hp.data` namespaces provide **experimental**
diagnostic summaries and multi-regime synthetic EEG-like dataset utilities
for phantom-brain workflows. All metrics carry explicit model- and
measurement-relative guardrails per [Domain Model Guardrails](../developer/domain-model-guardrails.md)
and are **never** clinical or biological indicators.

## Metric Definitions & Sign Conventions

- **Trajectory summary (`hp.metrics.trajectory_summary`)**: computes leading-time
  `mean`, `std`, `rms`, `min_val`, `max_val`, `peak_to_peak`, and scaled `L2`
  energy (`dt * sum x^2`) preserving `float32` operands.
- **Spectral density & aperiodic slope (`hp.metrics.power_spectral_density`,
  `hp.metrics.psd_slope`)**: estimates one-sided Parseval-normalized Welch /
  periodogram PSD (`dt / sum(w^2)` with interior frequency bins doubled) and
  fits the signed log10-log10 slope $\beta$ in $P(f) \sim f^\beta$.
  - Sign convention: white noise yields $\beta \approx 0$, Brownian random walks yield
    $\beta \approx -2$, and fractional additive-noise processes $D_C^\alpha y = \xi$
    scale near $\beta \approx -2\alpha$. `diagnostics["aperiodic_exponent"]` records
    $-\beta$.
- **Detrended Fluctuation Analysis (`hp.metrics.dfa_exponent`)**: integrates
  the zero-meaned signal per channel, detrends linear trends across log-spaced
  window scales $s$ via closed-form least squares, and fits
  $\log_{10} F(s) \sim \alpha_{\mathrm{DFA}} \log_{10} s$
  ($\approx 0.5$ for uncorrelated white noise; $\approx 1.5$ for Brownian motion).
- **Avalanche cascades (`hp.metrics.avalanche_metrics`)**: z-scores each channel
  over time, thresholds excursions (`abs` or `positive` above `threshold_sd`),
  groups contiguous active time bins separated by silent bins, and estimates
  the discrete Clauset-Shalizi-Newman size power-law exponent
  $\tau = 1 + N / \sum_k \ln(S_k / 0.5)$ when at least `min_avalanches` cascades
  occur. When too few cascades occur or variance is zero, it reports
  `valid=False` and `point=None` with an explicit warning rather than fabricating
  an exponent.
- **Branching ratio (`hp.metrics.branching_ratio`)**:
  - `mode="ols"` (default): centered lag-1 OLS regression slope of `x_{t+1}`
    on `x_t` per channel, separating subcritical (`< 1`), near-critical (`~1`),
    and supercritical (`> 1`) autocorrelation regimes across continuous or
    count processes.
  - `mode="ratio"`: active-bin ratio `A_{t+1} / A_t` on thresholded network
    activity counts.
- **Uncertainty summary (`hp.metrics.uncertainty_summary`)**: reports empirical
  coverage, calibration error, mean interval width / sharpness, RMSE, and the
  Winkler interval score relative to `nominal_coverage`.

## Point vs. Interval Separation (`hp.metrics.criticality.report`)

`hp.metrics.criticality.report(eeg, ...)` returns `hp.metrics.CriticalityReport`
with separate dictionaries:

- `point_estimates`: scalar point estimates (or `None` when invalid).
- `interval_estimates`: `(lower, upper)` bounds computed either deterministically
  from multi-channel normal standard errors / single-channel OLS/asymptotic/block
  SEs (`rng_key=None`) or via explicit-key JAX percentile bootstrapping
  (`rng_key=...`).
- `estimates`: full per-metric `hp.metrics.MetricEstimate` objects containing
  `interval_method`, `valid`, warnings, and per-channel diagnostics.

## Failure Modes & Measurement Caveats

- Short series (`n_time < 16` for DFA, `< 4` for branching ratio), insufficient
  frequency bins (`< 3`), or constant zero-variance series yield `valid=False`
  and `point=None`.
- Both point values and intervals depend strongly on sensor projection geometry
  (`LinearLeadField`), sampling step `dt`, frequency band `[fmin, fmax]`, and
  avalanche thresholds. A regime difference on synthetic `hp.data.generate_synthetic_eeg`
  runs demonstrates model-relative numerical controllability only.
