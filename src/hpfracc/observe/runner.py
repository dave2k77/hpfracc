"""Experimental forward observation runner and result contract."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_real_numeric_dtype
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config import Provenance, current_provenance
from hpfracc.prob._pytree import _export_pytree, _validate_finite_float
from hpfracc.solvers import SimulationResult
from hpfracc.typing import PRNGKey, PyTree

_RUN_CTX = "hpfracc.observe.run"
_VALID_MODES = ("deterministic", "probabilistic")


@dataclass(frozen=True, slots=True)
class ObservationResult:
    """Observed sensor trajectories generated from a latent simulation."""

    ts: PyTree | None
    signals: Any
    clean_signals: Any
    mode: str
    noise_scale: float | None
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export with non-clinical provenance metadata."""

        return {
            "ts": _export_pytree(self.ts),
            "signals": _export_pytree(self.signals),
            "clean_signals": _export_pytree(self.clean_signals),
            "mode": self.mode,
            "noise_scale": None
            if self.noise_scale is None
            else float(self.noise_scale),
            "disclaimer": self.disclaimer,
            "diagnostics": _export_pytree(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


def run(
    source: SimulationResult | PyTree,
    observation_model: Callable[[PyTree], Any],
    *,
    ts: PyTree | None = None,
    mode: str = "deterministic",
    noise_scale: float | None = None,
    rng_key: PRNGKey | None = None,
) -> ObservationResult:
    """Project simulated or raw latent trajectories through an observation model."""

    if not callable(observation_model):
        raise TypeError(
            "Expected callable observation_model, got "
            f"{type(observation_model).__name__}."
        )
    if mode not in _VALID_MODES:
        raise ValueError(f"Unknown observation mode {mode!r}; expected {_VALID_MODES}.")

    if mode == "deterministic":
        if noise_scale is not None:
            raise ValueError(
                "noise_scale must be None when mode='deterministic'; use "
                "mode='probabilistic' for noisy sensor observations."
            )
        sigma: float | None = None
    else:
        sigma = _validate_finite_float(noise_scale, name="noise_scale", positive=True)
        if rng_key is None:
            raise ValueError("mode='probabilistic' requires an explicit JAX rng_key.")

    if isinstance(source, SimulationResult):
        latent_state = source.latent_state
        ts_val = source.ts if ts is None else ts
    else:
        latent_state = source
        ts_val = ts

    jax, jnp = get_jax(_RUN_CTX), get_jnp(_RUN_CTX)
    clean_raw = observation_model(latent_state)
    clean_arr = jnp.asarray(clean_raw)
    validate_real_numeric_dtype(
        clean_arr.dtype, message="Expected real numeric observation signals."
    )
    work_dtype = jnp.result_type(clean_arr.dtype, float)
    clean_typed = jnp.asarray(clean_arr, dtype=work_dtype)

    if mode == "probabilistic":
        assert sigma is not None
        noise = jnp.asarray(sigma, dtype=work_dtype) * jax.random.normal(
            rng_key, clean_typed.shape, dtype=work_dtype
        )
        signals = clean_typed + noise
    else:
        signals = clean_typed

    return ObservationResult(
        ts=ts_val,
        signals=signals,
        clean_signals=clean_typed,
        mode=mode,
        noise_scale=sigma,
        disclaimer=NON_CLINICAL_DISCLAIMER,
        diagnostics={
            "signal_shape": list(signals.shape),
            "dtype": str(work_dtype),
        },
        metadata=current_provenance(
            config={
                "observation_mode": mode,
                "noise_scale": sigma,
                "observation_model": type(observation_model).__name__,
            }
        ),
    )
