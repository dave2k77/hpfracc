# v0.1.0 Validation Report Bundle

This directory contains the release validation, numerical/inference/scaling/criticality
benchmark, provenance, and executed checklist artifacts for HPFRACC `0.1.0`
(`2026-12-09`), graduating the package from the pre-alpha line (`0.1.0a2`) with
Phases A–D implemented on `main`.

Feature development and Phase D deliverables were established through commit
`c3f65521b5688decd3a0247762133af7bca94577` (`main`), and synchronized with `0.1.0`
version metadata (`pyproject.toml`, `src/hpfracc/_version.py`, `CITATION.cff`,
`CHANGELOG.md`, `uv.lock`, version-pinned tests, and status docs). Remote GitHub
Actions CI (`test (3.11–3.13)`, `lint`, `docs`, and non-gating `performance`)
triggers when `main` and `v0.1.0` are pushed to `origin`.

## Files

| File | Purpose |
| --- | --- |
| `provenance_cpu.json` | CPU runtime provenance (`Python 3.13.13`, `JAX 0.10.1`, `cpu:0`). |
| `provenance_gpu.json` | RTX 5070 CUDA 13 runtime provenance (`JAX 0.10.1`, `cuda:0`). |
| `validation_summary.csv` | 28-row aggregate operator/solver/hardening/history gate (`--check`). |
| `core_hardening.csv` | 12-row adaptive, implicit, and stable-weight core-hardening checks. |
| `history_validation.csv` | 8-row SOE, stable-weight, and bounded-forcing checks. |
| `operator_validation.csv` | 12-row Caputo and Riemann-Liouville analytic-reference error rows. |
| `solver_validation.csv` | 3-row scalar Caputo predictor-corrector solver refinement rows. |
| `baseline.csv` | 12-row local CPU baseline operator and solver timing rows. |
| `criticality_regime_control.csv` | 4-row model-relative phantom-brain, PSD slope, DFA, and branching benchmark (`--check`). |
| `inference_cpu.json` | 3-case CPU probabilistic VI, HMC+PPC, and conjugate SBC JSON report (`--check --json`). |
| `inference_gpu.json` | 3-case RTX 5070 CUDA 13 probabilistic VI, HMC+PPC, and SBC JSON report (`--check --json`). |
| `scaling_cpu.json` | 12-record CPU sequence-length, phantom-node, and `vmap` batching scaling report (`--check --json`). |
| `scaling_gpu.json` | 12-record RTX 5070 CUDA 13 scaling report with VRAM peaks (`--check --json`). |
| `release-checklist.md` | Executed `0.1.0` release checklist record. |

Artifact links:

- [`provenance_cpu.json`](provenance_cpu.json)
- [`provenance_gpu.json`](provenance_gpu.json)
- [`validation_summary.csv`](validation_summary.csv)
- [`core_hardening.csv`](core_hardening.csv)
- [`history_validation.csv`](history_validation.csv)
- [`operator_validation.csv`](operator_validation.csv)
- [`solver_validation.csv`](solver_validation.csv)
- [`baseline.csv`](baseline.csv)
- [`criticality_regime_control.csv`](criticality_regime_control.csv)
- [`inference_cpu.json`](inference_cpu.json)
- [`inference_gpu.json`](inference_gpu.json)
- [`scaling_cpu.json`](scaling_cpu.json)
- [`scaling_gpu.json`](scaling_gpu.json)
- [`release-checklist.md`](release-checklist.md)

## Generation Commands

Generated from the repository root with the locked CPU environment (and the
separate CUDA 13 environment for GPU artifacts with `XLA_FLAGS` unset):

```bash
uv run --frozen python -B -m hpfracc.cli info \
  > docs/validation/reports/v0.1.0/provenance_cpu.json

uv run --frozen python -B -m benchmarks.numerical.validation_summary --check \
  > docs/validation/reports/v0.1.0/validation_summary.csv

uv run --frozen python -B -m benchmarks.numerical.core_hardening --check \
  > docs/validation/reports/v0.1.0/core_hardening.csv

uv run --frozen python -B -m benchmarks.numerical.history_validation --check \
  > docs/validation/reports/v0.1.0/history_validation.csv

uv run --frozen python -B -m benchmarks.numerical.operator_validation.report \
  > docs/validation/reports/v0.1.0/operator_validation.csv

uv run --frozen python -B -m benchmarks.numerical.solver_validation.report \
  > docs/validation/reports/v0.1.0/solver_validation.csv

uv run --frozen python -B -m benchmarks.numerical.baseline \
  > docs/validation/reports/v0.1.0/baseline.csv

uv run --frozen python -B -m benchmarks.criticality.regime_control --check \
  > docs/validation/reports/v0.1.0/criticality_regime_control.csv

uv run --frozen python -B -m benchmarks.inference.suite --check --json \
  > docs/validation/reports/v0.1.0/inference_cpu.json

uv run --frozen python -B -m benchmarks.scaling.suite --check --json \
  > docs/validation/reports/v0.1.0/scaling_cpu.json

env -u XLA_FLAGS JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false "$HOME/.local/share/hpfracc/venv-cuda13/bin/python" -B \
  -m hpfracc.cli info > docs/validation/reports/v0.1.0/provenance_gpu.json

env -u XLA_FLAGS JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false "$HOME/.local/share/hpfracc/venv-cuda13/bin/python" -B \
  -m benchmarks.inference.suite --check --json > docs/validation/reports/v0.1.0/inference_gpu.json

env -u XLA_FLAGS JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false "$HOME/.local/share/hpfracc/venv-cuda13/bin/python" -B \
  -m benchmarks.scaling.suite --check --json > docs/validation/reports/v0.1.0/scaling_gpu.json
```

## Selected Verification Highlights

- **Pytest suites (`0.1.0`):** Full CPU suite passed (`1,345` passed, `1` deselected in `1206.62s`); CPU `-m performance` passed (`1` passed, `1,345` deselected in `1.23s`). RTX 5070 CUDA 13 `-m performance` passed (`1` passed, `1,345` deselected in `4.81s`), and focused dual-backend CUDA suite passed (`136` passed in `395.19s`).
- **Aggregate & scientific gates:** `hpfracc.cli validate --suite all` exited `0` (`validation_summary`, `criticality`, `inference`, `scaling`), and all four `{float32, float64} x {direct, stable}` `scientific_acceptance --check` configurations passed on both CPU and RTX 5070 CUDA 13.
- **Inference & scaling (`float32`):**
  - `vi_linear_fode`: `abs_error = 5.133e-3` on both CPU (`0.6690s`) and GPU (`1.0133s`, `dev_peak_B = 80.00 MiB`).
  - `hmc_linear_fode`: `ess = 400.0`, `rhat = 0.9953` (`112.04 ESS/s` CPU) / `rhat = 0.9957` (`69.71 ESS/s` GPU), `ppc_cov = 0.905`.
  - `sbc_conjugate_normal`: `chi2_pvalue = 0.7006` (CPU) / `0.5397` (GPU).
  - `scaling`: `sequence_caputo_fft` (`n=2048`) steady `0.3385 ms` CPU vs. `0.0616 ms` GPU (`dev_peak_B = 32.30 MiB`); `batching_vmap_solver` (`b=64, D=8`) achieves `6.09x` speedup on CPU vs. `62.36x` per-trajectory speedup on RTX 5070.
- **Packaging & experiments:** `experiments/manifests/{fode_vi_hmc_mvp,phantom_criticality_mvp}.manifest.json` regenerated and verified under `0.1.0`. `uv build` sdist (`hpfracc-0.1.0.tar.gz`) and wheel (`hpfracc-0.1.0-py3-none-any.whl`) declare only `jax>=0.4.30` runtime `Requires-Dist` and passed isolated outside-checkout venv checks (`jax==0.12.1`).

## Scope & Deferrals

- Experimental/provisional API stability tiers remain explicitly marked in [contract.md](../../../api/contract.md) and [reference.md](../../../api/reference.md).
- Post-Phase A numerical deferrals documented in [phase-a-completion.md](../../../developer/phase-a-completion.md#ratified-phase-a-deferrals) and multi-device sharding deferral (`jax.sharding` design only) in [adr-0003-multi-device-sharding.md](../../../developer/adr-0003-multi-device-sharding.md) remain open by design.
- HPFRACC remains strictly non-clinical research software; see [Domain Model Guardrails](../../../developer/domain-model-guardrails.md).

See also:

- [Validation Status](../../status.md)
- [Capability Matrix](../../capabilities.md)
- [Validation Methodology](../../methodology.md)
- [v0.1.0a2 Report Bundle](../v0.1.0a2/README.md)
