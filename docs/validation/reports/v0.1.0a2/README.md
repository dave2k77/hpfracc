# v0.1.0a2 Validation Report Bundle (Phase A Closure)

This directory contains the release-candidate validation, benchmark, crossover,
provenance, and executed checklist artifacts for HPFRACC `0.1.0a2` (2026-12-09),
closing Phase A on the reviewed scope and ratified post-Phase A deferrals.

Numerical implementation and full RTX 5070 CUDA 13 pytest (`1,300 passed, 1`
deselected) were established on commit
`88b9e5b2963ca445085a961bd911ddbe771ea763` (`main`), which also passed all
remote GitHub Actions CI jobs (`docs`, `lint`, `test (3.11)`, `test (3.12)`,
`test (3.13)`, and non-gating `performance`) in
[run 48245080561](https://github.com/dave2k77/hpfracc/actions/runs/48245080561).
Version synchronization (`0.1.0a2`), phase advancement (`Phase A -> Phase B`),
and these candidate artifacts were generated cleanly on top of `88b9e5b`.

## Files

| File | Purpose |
| --- | --- |
| `provenance_cpu.json` | CPU runtime provenance (`Python 3.13.13`, `JAX 0.10.1`, `cpu:0`). |
| `provenance_gpu.json` | RTX 5070 CUDA 13 runtime provenance (`JAX 0.10.1`, `cuda:0`). |
| `validation_summary.csv` | 28-row aggregate operator/solver/hardening/history gate (`--check`). |
| `core_hardening.csv` | 12-row adaptive, implicit, and stable-weight core-hardening checks. |
| `history_validation.csv` | 8-row SOE, stable-weight, and bounded-forcing checks. |
| `operator_validation.csv` | Detailed Caputo and Riemann-Liouville analytic-reference error rows. |
| `solver_validation.csv` | Scalar Caputo predictor-corrector solver refinement rows. |
| `baseline.csv` | Local CPU baseline operator and solver timing rows. |
| `cpu_crossover.json` | 25-row CPU baseline metrics for `memory_scaling --suite crossover`. |
| `gpu_crossover.json` | 25-row RTX 5070 CUDA 13 metrics + VRAM peaks for `--suite crossover`. |
| `release-checklist.md` | Executed `0.1.0a2` release checklist record. |

Artifact links:

- [`provenance_cpu.json`](provenance_cpu.json)
- [`provenance_gpu.json`](provenance_gpu.json)
- [`validation_summary.csv`](validation_summary.csv)
- [`core_hardening.csv`](core_hardening.csv)
- [`history_validation.csv`](history_validation.csv)
- [`operator_validation.csv`](operator_validation.csv)
- [`solver_validation.csv`](solver_validation.csv)
- [`baseline.csv`](baseline.csv)
- [`cpu_crossover.json`](cpu_crossover.json)
- [`gpu_crossover.json`](gpu_crossover.json)
- [`release-checklist.md`](release-checklist.md)

## Generation Commands

Generated from the repository root with the locked CPU environment (and the
separate CUDA 13 environment for GPU artifacts with `XLA_FLAGS` unset):

```bash
uv run --frozen python -B -m benchmarks.numerical.validation_summary --check \
  > docs/validation/reports/v0.1.0a2/validation_summary.csv

uv run --frozen python -B -m benchmarks.numerical.core_hardening --check \
  > docs/validation/reports/v0.1.0a2/core_hardening.csv

uv run --frozen python -B -m benchmarks.numerical.history_validation --check \
  > docs/validation/reports/v0.1.0a2/history_validation.csv

uv run --frozen python -B -m benchmarks.numerical.operator_validation.report \
  > docs/validation/reports/v0.1.0a2/operator_validation.csv

uv run --frozen python -B -m benchmarks.numerical.solver_validation.report \
  > docs/validation/reports/v0.1.0a2/solver_validation.csv

uv run --frozen python -B -m benchmarks.numerical.baseline \
  > docs/validation/reports/v0.1.0a2/baseline.csv

uv run --frozen python -B -m benchmarks.numerical.memory_scaling --suite crossover --check --json \
  > docs/validation/reports/v0.1.0a2/cpu_crossover.json

JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false "$HOME/.local/share/hpfracc/venv-cuda13/bin/python" -B \
  -m benchmarks.numerical.memory_scaling --suite crossover --check --json \
  > docs/validation/reports/v0.1.0a2/gpu_crossover.json
```

## Selected Verification Highlights

- `validation_summary.csv`: `28/28` rows passed on both CPU and RTX 5070 CUDA 13.
- `core_hardening.csv`: `12/12` rows passed on both CPU and RTX 5070 CUDA 13.
- `history_validation.csv`: `8/8` rows passed on both CPU and RTX 5070 CUDA 13.
- `scientific_acceptance --check`: all 4 `{float32, float64} x {direct, stable}` configurations passed on both CPU and RTX 5070 CUDA 13.
- `memory_scaling --suite crossover --check`: `25/25` rows passed on CPU and RTX 5070 (`caputo_soe_parallel` cuts GPU latency vs sequential from `10.348 ms -> 0.172 ms` at `(2048, 4)` and `40.484 ms -> 2.836 ms` at `(8192, 256)`; `solver_vmap_b256_d16` reaches `2.181 ms` vs `65.922 ms` on CPU, `30.23x`; `caputo_fft` `(8192, 256)` reaches `0.335 ms` vs `16.933 ms` on CPU, `50.62x`).
- Packaging: `uv build` wheel (`hpfracc-0.1.0a2-py3-none-any.whl`) declares only `jax>=0.4.30` at runtime and passed isolated install smoke checks outside the checkout (`hpfracc-0.1.0a2.tar.gz` also built).

## Scope & Deferrals

- Ratified post-Phase A deferrals (`SCI-001` adaptive error calibration, `SCI-003` conditioning, `soe_fit="legacy"` default / `alpha=0.3` 400-iter PGD floor, scalar SOE order, uncompressed solver histories, per-state solver orders `SOL-01`, nonuniform GL/RL, adaptive+implicit coupling, dense output, and provisional core API tiers) are recorded in [phase-a-completion.md](../../../developer/phase-a-completion.md#ratified-phase-a-deferrals).
- Passing validation rows apply strictly to the documented cases and tolerances.
- HPFRACC remains research software only; these artifacts do not establish clinical, diagnostic, biological, EEG, neural-mass, neural-field, or subject-specific validity.

See also:

- [Validation Status](../../status.md)
- [Capability Matrix](../../capabilities.md)
- [Validation Methodology](../../methodology.md)
- [Phase A Completion Programme](../../../developer/phase-a-completion.md)
