# Reproducible Experiments Workspace

`experiments/` holds versioned configuration files, helper runner scripts,
generated reports, and SHA-256 verification manifests for HPFRACC research
workflows.

> **Research Software Notice:** Outputs generated here (including synthetic EEG
> and criticality reports) are strictly model- and measurement-relative research
> artifacts. HPFRACC is not clinical, diagnostic, or subject-specific decision
> software.

## Layout

- `experiments/configs/` — typed `ExperimentConfig` JSON inputs.
- `experiments/scripts/` — thin command-line wrappers over `hp.cli`.
- `experiments/reports/` — deterministic JSON reports and SVG plot artifacts.
- `experiments/manifests/` — `ExperimentManifest` JSON records storing config
  SHA-256, artifact SHA-256 digests, and captured `Provenance`.

## Running and Verifying

Run a committed configuration and emit its report bundle and manifest:

```bash
uv run --frozen python -B experiments/scripts/run_manifest.py experiments/configs/fode_vi_hmc_mvp.json
uv run --frozen python -B experiments/scripts/run_manifest.py experiments/configs/phantom_criticality_mvp.json
```

Or invoke `hpfracc.cli` directly:

```bash
uv run --frozen python -B -m hpfracc.cli run-experiment experiments/configs/phantom_criticality_mvp.json \
  --output-dir experiments/reports/phantom_criticality_mvp \
  --manifest-path experiments/manifests/phantom_criticality_mvp.manifest.json

uv run --frozen python -B -m hpfracc.cli verify-manifest experiments/manifests/phantom_criticality_mvp.manifest.json
```
