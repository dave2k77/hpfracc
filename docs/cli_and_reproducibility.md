# CLI & Reproducibility

HPFRACC pairs its numerical core with a non-JAX-eager CLI (`hpfracc` /
`python -m hpfracc.cli`), typed SHA-256-hashable experiment configs, and
self-verifying manifests so reported figures and metrics stay traceable.

## Command-Line Interface (`hpfracc`)

Parsing arguments and printing `--help` do not import JAX; JAX loads lazily
only when `info`, `run-experiment`, or `validate` executes numerical code.

| Command | Purpose |
| --- | --- |
| `hpfracc info` | Print JSON runtime provenance (package version, git commit, JAX version/backend, visible devices, `x64` flag, Python/platform, UTC timestamp) |
| `hpfracc run-experiment <config.json> [--output-dir DIR] [--manifest-path FILE] [--no-plots]` | Execute a typed `ExperimentConfig` workflow and emit report JSON, optional SVG plots, and an `ExperimentManifest` |
| `hpfracc verify-manifest <manifest.json> [--base-dir DIR]` | Verify config SHA-256, artifact existence and SHA-256 digests, provenance presence, and non-clinical disclaimer |
| `hpfracc validate [--suite numerical\|criticality\|inference\|scaling\|all]` | Run built-in executable validation benchmark suites with `--check` |

Example commands using the committed MVP configurations in `experiments/`:

```bash
hpfracc info

hpfracc run-experiment experiments/configs/fode_vi_hmc_mvp.json \
  --output-dir /tmp/hpfracc_fode_demo

hpfracc verify-manifest experiments/manifests/phantom_criticality_mvp.manifest.json

hpfracc validate --suite numerical
```

From a source checkout without installing globally, prefix commands with
`uv run --frozen` (or `uv run --frozen python -B -m hpfracc.cli ...`).

## Supported Experiment Workflows

`hp.config.SUPPORTED_WORKFLOWS` currently defines three deterministic,
`float32`-preserving workflows runnable via `hp.config.run_experiment` or the
CLI:

1. `"fode_recovery"` — Differentiable `NeuralFODE` parameter recovery with
   `hp.train.Trainer` and trajectory SVG artifact.
2. `"probabilistic_vi_hmc"` — Warm-started `fit_vi` $\to$ `sample_hmc` $\to$
   `posterior_predictive_check` calibration workflow with trajectory and
   posterior SVG artifacts.
3. `"phantom_criticality"` — Synthetic `PhantomBrain` $\to$ `LinearLeadField`
   $\to$ `generate_synthetic_eeg` $\to$ `criticality.report` pipeline emitting
   report JSON and connectome/spectrum/trajectory SVGs.

## Runtime Provenance & Manifest Schema

Capture runtime context programmatically with `hp.config.current_provenance`:

```python
import json
import hpfracc as hp

prov = hp.config.current_provenance(config={"experiment": "relaxation_sweep"})
print(json.dumps(prov.to_dict(), indent=2))
```

`ExperimentManifest` stores:

- `config` and canonical `config_sha256` (computed from sorted, finite JSON
  without pickle);
- `provenance` (`Provenance` snapshot);
- `summary` (workflow metrics and diagnostic flags);
- `artifacts` and `artifact_sha256` (relative paths mapped to SHA-256 digests);
- `disclaimer` (`hp.brain.NON_CLINICAL_DISCLAIMER`).

## Publication Reproducibility Checklist

When reporting HPFRACC results in papers, theses, or technical reports, record:

- HPFRACC version (`hp.__version__`) and git commit hash (or release tag);
- JAX version, backend (`cpu` / `cuda` / `tpu`), device name, and
  `jax_enable_x64` setting plus actual output array `.dtype`;
- Exact operator/solver class, `history` policy, `weight_evaluation`, `soe_fit`
  / `soe_scan`, `dt` or node grid, and fractional order `order`;
- Explicit JAX `PRNGKey` seeds for stochastic, synthetic data, VI/HMC, or
  bootstrap runs;
- Verification output from `hpfracc verify-manifest` alongside the exact
  `ExperimentConfig` JSON;
- Stability tier (`Provisional` / `Experimental`) and non-clinical scope note
  from [Research Usage Policy](research_usage.md).
