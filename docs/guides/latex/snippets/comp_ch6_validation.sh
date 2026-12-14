uv run --frozen python -B -m hpfracc.cli validate --suite all

uv run --frozen python -m benchmarks.numerical.validation_summary --check
uv run --frozen python -m benchmarks.numerical.core_hardening --check
uv run --frozen python -m benchmarks.numerical.history_validation --check
uv run --frozen python -m benchmarks.numerical.memory_scaling --check
uv run --frozen python -m benchmarks.criticality.regime_control --check
uv run --frozen python -m benchmarks.inference.suite --check --json
uv run --frozen python -m benchmarks.scaling.suite --check --json
