# Criticality & Regime-Control Benchmarks

Model- and measurement-relative checks verifying:

1. `PhantomBrain` Wilson-Cowan regime separation across `subcritical`,
   `near_critical`, and `supercritical` presets.
2. Spectral slope tracking `-2 * alpha` across fractional additive-noise orders.
3. DFA correlation exponent separation between white noise (`~0.5`) and
   Brownian motion (`~1.5`).
4. Lag-1 branching ratio recovery, active-cascade avalanche exponents, and
   explicit `valid=False` diagnostics on degenerate zero-variance signals.

Run:

```bash
uv run --frozen python -m benchmarks.criticality.regime_control --check
```
