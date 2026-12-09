# HPFRACC v0.1.0a2 Executed Candidate Checklist

Status: Executed Phase A closure release record for `0.1.0a2` (2026-12-09).

Numerical baseline commit: `88b9e5b2963ca445085a961bd911ddbe771ea763` (`main`,
GitHub Actions [run 48245080561](https://github.com/dave2k77/hpfracc/actions/runs/48245080561)
— `docs`, `lint`, `test (3.11)`, `test (3.12)`, `test (3.13)`, and `performance` all
succeeded). Only version metadata, lockfile version, phase-transition documentation,
version-pinned assertions, and this report bundle were added on top of `88b9e5b`.

## 1. Repository State

- [x] Confirm the tree contains only intended `0.1.0a2` release metadata, phase-transition docs, and `docs/validation/reports/v0.1.0a2/` artifacts.
- [x] Review diff and confirm clean whitespace (`git diff --check`) on branch `main`.

## 2. Environment Reproducibility

- [x] Synchronize locked CPU environment with CI uv version:
  `uvx --from 'uv==0.11.21' uv lock` (changed only `hpfracc` `0.1.0a1 -> 0.1.0a2`) and `uvx --from 'uv==0.11.21' uv sync --locked --extra dev`.
- [x] Capture CPU provenance (`Python 3.13.13`, `JAX 0.10.1`, `cpu:0`, `Linux-7.3.0-11-generic-x86_64-with-glibc2.44`) in [`provenance_cpu.json`](provenance_cpu.json).
- [x] Capture CUDA 13 provenance (`cuda:0` NVIDIA GeForce RTX 5070 Laptop GPU, `JAX 0.10.1`, `XLA_FLAGS` unset) in [`provenance_gpu.json`](provenance_gpu.json).

## 3. Tests, Lint, and CI

- [x] Verified remote Python `3.11`–`3.13` CPU CI, `lint`, `docs`, and non-gating `performance` on identical numerical commit `88b9e5b` in [run 48245080561](https://github.com/dave2k77/hpfracc/actions/runs/48245080561).
- [x] Run local CPU documentation guards (`uv run --frozen python -B -m pytest tests/unit/test_docs_consistency.py tests/unit/test_development_status_docs.py tests/unit/test_public_api.py tests/unit/test_contracts.py tests/unit/test_provenance.py -q` — `42 passed in 0.59s`).
- [x] Run full local CPU pytest (`uv run --frozen python -B -m pytest -q` — `1,300 passed, 1 deselected in 1037.31s`) and separate performance check (`uv run --frozen python -B -m pytest -m performance -q` — `1 passed, 1,300 deselected in 1.13s`).
- [x] Record RTX 5070 CUDA 13 full-suite verification on numerical base `88b9e5b` (`1,300` passed, `1` deselected in `1891.81s`; `-m performance` `1` passed in `1.47s`) plus `0.1.0a2` CUDA checks (`75 passed in 125.97s` over `test_gpu_and_parallel_features.py`, `test_docs_consistency.py`, and `test_provenance.py`, and `1` `-m performance` pass in `1.53s`).
- [x] Run locked Ruff lint (`uv run --frozen ruff check .` with `ruff 0.16.7`) with `0` errors.

## 4. Documentation Build

- [x] Build MkDocs site in strict mode (`uv run --frozen mkdocs build --strict`) cleanly without HPFRACC-caused warnings.

## 5. Numerical Validation Reports & Crossover Benchmarks

- [x] Run `validation_summary --check` (`28/28` passed -> [`validation_summary.csv`](validation_summary.csv)), `core_hardening --check` (`12/12` passed -> [`core_hardening.csv`](core_hardening.csv)), and `history_validation --check` (`8/8` passed -> [`history_validation.csv`](history_validation.csv)) on CPU and re-verify `--check` exits `0` on RTX 5070 CUDA 13.
- [x] Run `operator_validation.report` -> [`operator_validation.csv`](operator_validation.csv) and `solver_validation.report` -> [`solver_validation.csv`](solver_validation.csv).
- [x] Run `scientific_acceptance --check` across all 4 `{float32, float64} x {direct, stable}` configurations on both CPU and RTX 5070 CUDA 13.
- [x] Run `memory_scaling --suite crossover --check --json` on CPU -> [`cpu_crossover.json`](cpu_crossover.json) (`25/25` rows, `passed=True`) and RTX 5070 CUDA 13 -> [`gpu_crossover.json`](gpu_crossover.json) (`25/25` rows, `passed=True`), plus `memory_scaling --suite operators --check` on RTX 5070.

## 6. Baseline Benchmark & Examples

- [x] Run `baseline` -> [`baseline.csv`](baseline.csv) with companion provenance JSON.
- [x] Run all 4 `examples/fractional_ode/*.py` scripts cleanly on both CPU and RTX 5070 CUDA 13 (`caputo_operator.py`, `caputo_solver.py`, `probabilistic_calibration.py`, `train_neural_fode.py`).

## 7. Version, Changelog, Citation, & Packaging

- [x] Synchronize `0.1.0a2` (`2026-12-09`) across `pyproject.toml`, `src/hpfracc/_version.py`, `CITATION.cff`, `CHANGELOG.md`, `uv.lock`, and version-pinned tests (`test_public_api.py`, `test_contracts.py`, `test_provenance.py`).
- [x] Transition `Active phase: Phase B` and `Latest tagged release: 0.1.0a2` consistently across status docs, leaving [`docs/developer/release-checklist.md`](../../../developer/release-checklist.md) unchecked (`0` checked boxes).
- [x] Build sdist (`hpfracc-0.1.0a2.tar.gz`) and wheel (`hpfracc-0.1.0a2-py3-none-any.whl`) with `uv build`, verify runtime `Requires-Dist` declares only `jax>=0.4.30`, install into an isolated venv (`/tmp/hpfracc_release_venv`), and pass out-of-tree smoke checks (`hpfracc.__version__ == "0.1.0a2"`, parallel SOE `caputo` + `jit(grad)`, `select_soe_poles`, `grid_calibrate_scalar`, `simulate_stochastic_ensemble`, and float32 `weighted_quantile(..., q=1.0)`).

## 8. Phase A Deferral Scope Sign-Off

- [x] Explicitly record ratified post-Phase A deferrals in [`phase-a-completion.md`](../../../developer/phase-a-completion.md#ratified-phase-a-deferrals): general state-dependent adaptive calibration (`SCI-001`) and fixed-order cancellation (`SCI-003`), `soe_fit="legacy"` default / `alpha=0.3` 400-iter PGD floor / uncompressed solver histories (`A2`), per-state deterministic solver orders (`SOL-01`), nonuniform GL/RL, adaptive+implicit coupling, dense output, and provisional core API tiers (`A3`).
- [x] Retain research-only, non-clinical, and non-diagnostic disclaimers across README and docs.
