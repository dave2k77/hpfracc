# Contributing

HPFRACC is research software for fractional calculus and fractional dynamical
systems. Contributions should preserve the project priority order:

1. Numerical correctness.
2. Numerical stability.
3. Differentiability.
4. Reproducibility and provenance.
5. Performance on CPU and single accelerator.

Public scientific functionality should include mathematical assumptions,
validation evidence, known failure modes, and a stability-tier designation.

## Collaboration & Attribution

Shared guidance for coding agents lives in
[`AGENTS.md`](https://github.com/drc-sciml-research-lab/hpfracc/blob/main/AGENTS.md). Keep
project files and documentation agent-neutral. Authorship and contributor
credits are for human contributors only.

## Reproducible Development Checks

From the repository root:

```bash
uv sync --locked --extra dev
uv run --frozen ruff check .
uv run --frozen python -m pytest
uv run --frozen mkdocs build --strict
uv run --frozen python scripts/check_docs.py site /
uv run --frozen mkdocs build --strict --config-file mkdocs.pages.yml
uv run --frozen python scripts/check_docs.py site /hpfracc/
uv run --frozen python -m benchmarks.numerical.validation_summary --check
```

When intentionally changing dependencies, edit `pyproject.toml`, run `uv lock`,
review the lockfile diff, then synchronize again with `--locked`. Ordinary checks
must not silently re-resolve project dependencies.

CI pins `uv 0.11.21` and uses these same locked/frozen commands across Python
3.11–3.13 on CPU; lint, strict docs, built-site audits, and packaging checks
are gating jobs. The separate performance job remains non-gating because timing
is machine-dependent.

## Validation & Historical Records

- Use the [Capability & Evidence Matrix](validation/capabilities.md) to
  distinguish implemented support from validated combinations.
- Maintain the [Bug Resolution Tracker](developer/bug-resolution-tracker.md) as
  issues are investigated and fixed.
- Preserve historical audit and golden files under `docs/validation/audits/`,
  `docs/validation/reports/`, and `tests/regression/golden/`; new evidence
  belongs in a new revision-identified bundle.
- Check the [Roadmap](developer/roadmap.md) and
  [Domain Model Guardrails](developer/domain-model-guardrails.md) before
  expanding domain-layer claims.
