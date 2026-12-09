# HPFRACC v0.1.0 Executed Candidate Checklist

Status: Executed research release record for `0.1.0` (`2026-12-09`).

Baseline commit: `c3f65521b5688decd3a0247762133af7bca94577` (`main`, Phase D Increment D2). Version metadata (`0.1.0`), lockfile version (`uv==0.11.21`), regenerated `experiments/manifests/`, updated status docs, and this report bundle were added atop `c3f6552`.

## 1. Repository State

- [x] Confirm the tree contains only intended `0.1.0` release metadata, phase/roadmap updates, regenerated `experiments/` manifests, and `docs/validation/reports/v0.1.0/` artifacts.
- [x] Review diff and confirm clean whitespace (`git diff --check`) on branch `main`.

## 2. Environment Reproducibility

- [x] Synchronize locked CPU environment with CI uv version:
  `uvx --from 'uv==0.11.21' uv lock` (changed only `hpfracc` `0.1.0a2 -> 0.1.0`) and `uvx --from 'uv==0.11.21' uv sync --locked --extra dev`.
- [x] Capture CPU provenance (`Python 3.13.13`, `JAX 0.10.1`, `cpu:0`, `Linux-7.3.0-11-generic-x86_64-with-glibc2.44`) in [`provenance_cpu.json`](provenance_cpu.json).
- [x] Capture CUDA 13 provenance (`cuda:0` NVIDIA GeForce RTX 5070 Laptop GPU, `JAX 0.10.1`, `XLA_FLAGS` unset) in [`provenance_gpu.json`](provenance_gpu.json).

## 3. Tests, Lint, and Docs

- [x] Run full local CPU pytest (`uv run --frozen python -B -m pytest -q` — `1,345` passed, `1` deselected in `1206.62s`) and CPU `-m performance` (`1` passed, `1,345` deselected in `1.23s`).
- [x] Run RTX 5070 CUDA 13 `-m performance` (`1` passed, `1,345` deselected in `4.81s`) and focused dual-backend CUDA 13 unit/integration suite (`136` passed in `395.19s`).
- [x] Run documentation/contract/provenance/phase guards (`test_docs_consistency.py`, `test_development_status_docs.py`, `test_public_api.py`, `test_contracts.py`, `test_provenance.py`, `test_phase_d_infra_viz.py`, `test_phase_d_benchmarks_docs.py`) after final doc/checklist writes.
- [x] Run locked Ruff lint (`uv run --frozen ruff check .` with `ruff 0.16.7`) with `0` errors.
- [x] Build MkDocs site in strict mode (`uv run --frozen mkdocs build --strict`) cleanly without HPFRACC-caused warnings.
- Note: Remote GitHub Actions CI (`test (3.11–3.13)`, `lint`, `docs`, and non-gating `performance`) triggers upon pushing `main` and annotated tag `v0.1.0`.

## 4. Numerical, Criticality, Inference, and Scaling Validation

- [x] Run `hpfracc.cli validate --suite all` cleanly on CPU (`numerical`, `criticality`, `inference`, and `scaling` all exited `0`).
- [x] Capture CPU report artifacts (`validation_summary.csv`, `core_hardening.csv`, `history_validation.csv`, `operator_validation.csv`, `solver_validation.csv`, `baseline.csv`, `criticality_regime_control.csv`, [`inference_cpu.json`](inference_cpu.json), [`scaling_cpu.json`](scaling_cpu.json)).
- [x] Capture and verify RTX 5070 CUDA 13 report artifacts (`validation_summary --check`, `core_hardening --check`, `history_validation --check`, `regime_control --check`, [`inference_gpu.json`](inference_gpu.json), [`scaling_gpu.json`](scaling_gpu.json)).
- [x] Run all four `{float32, float64} x {direct, stable}` `scientific_acceptance --check` variants cleanly on both CPU and RTX 5070 CUDA 13.

## 5. Examples and Experiment Manifests

- [x] Run all 9 example scripts on CPU (`examples/fractional_ode/{caputo_operator,caputo_solver,train_neural_fode,probabilistic_calibration}.py`, `examples/sciml/{graph_coupled_fode,pinn_caputo_recovery,probabilistic_vi_hmc,train_neural_fsde}.py`, `examples/phantom_brain/phantom_eeg_criticality.py`) and representative GPU examples (`caputo_solver.py`, `probabilistic_vi_hmc.py`, `phantom_eeg_criticality.py`) on RTX 5070 CUDA 13.
- [x] Regenerate and verify both `0.1.0` experiment bundles (`experiments/manifests/fode_vi_hmc_mvp.manifest.json` and `experiments/manifests/phantom_criticality_mvp.manifest.json` via `hpfracc.cli verify-manifest`).

## 6. Version, Citation, and Packaging

- [x] Synchronize `0.1.0` (`2026-12-09`) across `pyproject.toml` (`Development Status :: 3 - Alpha`), `src/hpfracc/_version.py`, `CITATION.cff`, `CHANGELOG.md`, `uv.lock`, and version-pinned tests.
- [x] Keep [`docs/developer/release-checklist.md`](../../../developer/release-checklist.md) unchecked (`0` checked boxes) and `Active phase: Phase D` / `Latest tagged release: 0.1.0` consistent across guarded docs.
- [x] Build sdist (`hpfracc-0.1.0.tar.gz`) and wheel (`hpfracc-0.1.0-py3-none-any.whl`), confirm runtime `Requires-Dist` declares only `jax>=0.4.30`, install into an isolated venv (`/tmp/hpfracc_v010_venv`), and pass out-of-checkout smoke checks (`hpfracc.__version__ == "0.1.0"`).
- [x] Retain explicit stability tiers (`Provisional` / `Experimental`), post-Phase A deferrals, `ADR 0003` forward-compatible multi-device design note, and non-clinical research-only disclaimers across README, API docs, and domain-model outputs.
