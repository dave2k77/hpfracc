# Cookbook 3: Phantom-Brain Pipelines, Criticality Metrics, and Reproducible Manifests

This tutorial demonstrates the full experimental `hp.brain` -> `hp.observe` ->
`hp.data` -> `hp.metrics` -> `hp.viz` pipeline and manifest verification via
`hp.cli`.

> **Guardrails:** Review [Domain Model Guardrails](../developer/domain-model-guardrails.md)
> before interpreting any synthetic connectome or criticality output. All
> quantities here are strictly model- and measurement-relative research outputs
> with no biological or clinical claims.

## 1. End-to-End Synthetic Phantom Simulation and Criticality Report

```python
import jax
import jax.numpy as jnp
import hpfracc as hp

k_conn, k_lead, k_data, k_rep = jax.random.split(jax.random.PRNGKey(2026), 4)
connectome = hp.brain.random_modular(
    12, n_modules=3, p_intra=0.65, p_inter=0.1, rng_key=k_conn, target_spectral_radius=1.0
)
node_model = hp.brain.FractionalWilsonCowan(connectivity=connectome)
lead_field = hp.observe.LinearLeadField.synthetic(
    6, 12, rng_key=k_lead, zero_mean_reference=True
)
phantom = hp.brain.PhantomBrain(
    connectome=connectome,
    node_model=node_model,
    observation=lead_field,
    diffusion=lambda t, s, p, *, rng_key=None, inputs=None: jnp.full_like(s, p.get("sigma", 0.03)),
)

ts = jnp.linspace(0.0, 20.0, 401, dtype=jnp.float32)
solver = hp.solvers.PredictorCorrector(
    dt=float(ts[1] - ts[0]), order=jnp.asarray(0.8, dtype=jnp.float32)
)
dataset = hp.data.generate_synthetic_eeg(
    phantom,
    ts=ts,
    solver=solver,
    regimes=hp.data.default_regime_specs(),
    trials_per_regime=1,
    rng_key=k_data,
    stochastic=True,
    observation_noise_scale=0.02,
)

for idx, label in enumerate(dataset.regime_labels):
    rep = hp.metrics.criticality.report(
        dataset.signals[idx],
        dt=float(ts[1] - ts[0]),
        metrics=("psd_slope", "dfa", "avalanche", "branching_ratio"),
        rng_key=jax.random.fold_in(k_rep, idx),
        min_avalanches=5,
    )
    print(label, rep.point_estimates, rep.interval_estimates)
```

Notice how `CriticalityReport` separates point estimates from bootstrap/regression
interval estimates, and reports `None` (`valid=False`) when a signal is
degenerate or below sample-size thresholds. See
[Criticality Metrics Theory](../theory/criticality_metrics.md).

## 2. Dependency-Free SVG Plots with `hp.viz`

Every plotting helper renders self-contained SVG with `NON_CLINICAL_DISCLAIMER`
and optional `ax=` Matplotlib delegation:

```python
conn_svg = hp.viz.plot_connectome(connectome, title="Synthetic Connectome")
conn_svg.save("/tmp/connectome.svg")

spec = hp.metrics.power_spectral_density(dataset.signals[1], dt=float(ts[1] - ts[0]))
spec_svg = hp.viz.plot_spectrum(spec.frequencies, jnp.mean(spec.psd, axis=1))
spec_svg.save("/tmp/spectrum.svg")
```

## 3. Typed Configs, Manifest Verification, and CLI Validation

Use `hp.config.ExperimentConfig` and `hp.cli` to lock configurations by
canonical SHA-256 hash and verify every emitted report and SVG artifact:

```bash
uv run --frozen python -B -m hpfracc.cli info
uv run --frozen python -B -m hpfracc.cli verify-manifest experiments/manifests/phantom_criticality_mvp.manifest.json
uv run --frozen python -B -m hpfracc.cli validate --suite criticality
```
