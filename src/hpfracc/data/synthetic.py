"""Experimental synthetic EEG-like dataset generation and pickle-free I/O."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.brain.phantom import PhantomBrain
from hpfracc.config import Provenance, RuntimeTarget, current_provenance
from hpfracc.prob._pytree import (
    _export_pytree,
    _split_key_grid,
    _validate_finite_float,
    _validate_positive_int,
)
from hpfracc.solvers import PredictorCorrector
from hpfracc.typing import PRNGKey, PyTree

_DATA_CTX = "hpfracc.data.synthetic"
_MANIFEST_KEY = "__hpfracc_dataset_manifest__"


@dataclass(frozen=True)
class RegimeSpec:
    """Configuration for one named synthetic dynamical regime."""

    name: str
    params: dict[str, float]
    order: float | None = None
    initial_e: float = 0.15
    initial_i: float = 0.10
    initial_jitter: float = 0.03

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Expected non-empty regime name, got {self.name!r}.")
        _validate_finite_float(self.initial_e, name="initial_e", nonnegative=True)
        _validate_finite_float(self.initial_i, name="initial_i", nonnegative=True)
        _validate_finite_float(
            self.initial_jitter, name="initial_jitter", nonnegative=True
        )
        if self.order is not None:
            ord_val = _validate_finite_float(self.order, name="order", unit_open=True)
            object.__setattr__(self, "order", ord_val)
        cleaned = {
            str(k): _validate_finite_float(v, name=f"params[{k!r}]")
            for k, v in self.params.items()
        }
        object.__setattr__(self, "params", cleaned)


@dataclass(frozen=True, slots=True)
class SyntheticEEGDataset:
    """Batched multi-regime synthetic EEG-like trajectories and provenance."""

    ts: Any
    signals: Any
    clean_signals: Any
    latent_states: Any
    regime_labels: tuple[str, ...]
    trial_params: tuple[dict[str, float], ...]
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of the dataset arrays and provenance."""

        return {
            "ts": _export_pytree(self.ts),
            "signals": _export_pytree(self.signals),
            "clean_signals": _export_pytree(self.clean_signals),
            "latent_states": _export_pytree(self.latent_states),
            "regime_labels": list(self.regime_labels),
            "trial_params": [dict(p) for p in self.trial_params],
            "disclaimer": self.disclaimer,
            "diagnostics": _export_pytree(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


def default_regime_specs() -> tuple[RegimeSpec, ...]:
    """Return calibrated subcritical, near-critical, and supercritical presets."""

    return (
        RegimeSpec(
            name="subcritical",
            params={"g": 0.2, "p_ext": -0.2, "c_ei": 12.0},
            order=0.65,
            initial_e=0.10,
            initial_i=0.10,
        ),
        RegimeSpec(
            name="near_critical",
            params={"g": 0.45, "p_ext": 0.3, "c_ei": 12.0},
            order=0.80,
            initial_e=0.12,
            initial_i=0.10,
        ),
        RegimeSpec(
            name="supercritical",
            params={"g": 2.5, "p_ext": 0.3, "c_ei": 12.0},
            order=0.90,
            initial_e=0.15,
            initial_i=0.10,
        ),
    )


def _solver_with_order(
    solver: PredictorCorrector, order: float | None, *, dtype: Any, jnp: Any
) -> PredictorCorrector:
    if order is None:
        return solver
    return PredictorCorrector(
        dt=solver.dt,
        order=jnp.asarray(order, dtype=dtype),
        weight_evaluation=solver.weight_evaluation,
    )


def generate_synthetic_eeg(
    phantom: PhantomBrain,
    *,
    ts: PyTree,
    solver: PredictorCorrector,
    regimes: Sequence[RegimeSpec] | None = None,
    trials_per_regime: int = 2,
    rng_key: PRNGKey,
    stochastic: bool = False,
    observation_noise_scale: float = 0.01,
) -> SyntheticEEGDataset:
    """Generate a multi-regime synthetic EEG-like dataset from ``PhantomBrain``."""

    if not isinstance(phantom, PhantomBrain):
        raise TypeError(f"Expected PhantomBrain, got {type(phantom).__name__}.")
    if phantom.observation is None:
        raise ValueError(
            "generate_synthetic_eeg requires phantom.observation (LinearLeadField)."
        )
    if not isinstance(solver, PredictorCorrector):
        raise TypeError(
            f"Expected PredictorCorrector solver, got {type(solver).__name__}."
        )
    n_trials = _validate_positive_int(trials_per_regime, name="trials_per_regime")
    if not isinstance(stochastic, bool):
        raise TypeError(f"Expected boolean stochastic flag, got {stochastic!r}.")
    noise_sigma = _validate_finite_float(
        observation_noise_scale, name="observation_noise_scale", nonnegative=True
    )
    regime_specs = default_regime_specs() if regimes is None else tuple(regimes)
    if not regime_specs:
        raise ValueError("Expected non-empty regimes sequence.")

    jax, jnp = get_jax(_DATA_CTX), get_jnp(_DATA_CTX)
    ts_arr = jnp.asarray(ts)
    base_state = phantom.initial_state(
        e0=regime_specs[0].initial_e, i0=regime_specs[0].initial_i
    )
    work_dtype = base_state.dtype
    total_runs = len(regime_specs) * n_trials
    run_keys = _split_key_grid(rng_key, total_runs, 2, ctx=_DATA_CTX)

    signals_list = []
    clean_list = []
    latent_list = []
    labels: list[str] = []
    trial_params: list[dict[str, float]] = []

    obs_mode = "probabilistic" if noise_sigma > 0.0 else "deterministic"
    obs_sigma = noise_sigma if noise_sigma > 0.0 else None

    run_idx = 0
    for spec in regime_specs:
        trial_solver = _solver_with_order(solver, spec.order, dtype=work_dtype, jnp=jnp)
        y_base = phantom.initial_state(
            e0=spec.initial_e, i0=spec.initial_i, dtype=work_dtype
        )
        for _ in range(n_trials):
            init_key, sim_key = run_keys[run_idx]
            run_idx += 1
            if spec.initial_jitter > 0.0:
                jitter = jnp.asarray(spec.initial_jitter, dtype=work_dtype) * (
                    jax.random.normal(init_key, y_base.shape, dtype=work_dtype)
                )
                y0 = jnp.clip(
                    y_base + jitter,
                    jnp.asarray(0.0, dtype=work_dtype),
                    jnp.asarray(1.0, dtype=work_dtype),
                )
            else:
                y0 = y_base

            out = phantom.simulate(
                ts=ts_arr,
                solver=trial_solver,
                initial_state=y0,
                params=spec.params,
                rng_key=sim_key,
                stochastic=stochastic,
                observe=True,
                observation_mode=obs_mode,
                observation_noise_scale=obs_sigma,
            )
            assert out.observation is not None
            signals_list.append(out.observation.signals)
            clean_list.append(out.observation.clean_signals)
            latent_list.append(out.simulation.latent_state)
            labels.append(spec.name)
            record = dict(spec.params)
            if spec.order is not None:
                record["order"] = float(spec.order)
            trial_params.append(record)

    signals_arr = jnp.stack(signals_list, axis=0)
    clean_arr = jnp.stack(clean_list, axis=0)
    latent_arr = jnp.stack(latent_list, axis=0)

    return SyntheticEEGDataset(
        ts=ts_arr,
        signals=signals_arr,
        clean_signals=clean_arr,
        latent_states=latent_arr,
        regime_labels=tuple(labels),
        trial_params=tuple(trial_params),
        disclaimer=NON_CLINICAL_DISCLAIMER,
        diagnostics={
            "n_trials_total": total_runs,
            "trials_per_regime": n_trials,
            "regimes": [spec.name for spec in regime_specs],
            "stochastic": stochastic,
            "observation_noise_scale": noise_sigma,
            "dtype": str(signals_arr.dtype),
        },
        metadata=current_provenance(
            config={
                "generator": "generate_synthetic_eeg",
                "regimes": [spec.name for spec in regime_specs],
                "trials_per_regime": n_trials,
                "stochastic": stochastic,
                "observation_noise_scale": noise_sigma,
            }
        ),
    )


def save_synthetic_dataset(
    path: str | Path,
    dataset: SyntheticEEGDataset,
) -> Path:
    """Save a :class:`SyntheticEEGDataset` into a pickle-free ``.npz`` archive."""

    if not isinstance(dataset, SyntheticEEGDataset):
        raise TypeError(f"Expected SyntheticEEGDataset, got {type(dataset).__name__}.")
    import numpy as np

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "format_version": 1,
        "regime_labels": list(dataset.regime_labels),
        "trial_params": [dict(p) for p in dataset.trial_params],
        "disclaimer": dataset.disclaimer,
        "diagnostics": _export_pytree(dataset.diagnostics),
        "metadata": dataset.metadata.to_dict(),
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    arrays = {
        "ts": np.asarray(dataset.ts),
        "signals": np.asarray(dataset.signals),
        "clean_signals": np.asarray(dataset.clean_signals),
        "latent_states": np.asarray(dataset.latent_states),
        _MANIFEST_KEY: np.frombuffer(manifest_bytes, dtype=np.uint8),
    }
    with target.open("wb") as handle:
        np.savez(handle, **arrays)
    return target


def load_synthetic_dataset(path: str | Path) -> SyntheticEEGDataset:
    """Load a pickle-free ``.npz`` synthetic EEG archive into JAX arrays."""

    import numpy as np

    target = Path(path)
    jnp = get_jnp(_DATA_CTX)
    with np.load(target, allow_pickle=False) as zf:
        if _MANIFEST_KEY not in zf:
            raise ValueError(f"Missing HPFRACC dataset manifest in {target}.")
        raw_manifest = bytes(zf[_MANIFEST_KEY].tolist()).decode("utf-8")
        manifest = json.loads(raw_manifest)
        raw_prov = manifest["metadata"]
        prov = Provenance(
            package_version=raw_prov["package_version"],
            commit_hash=raw_prov.get("commit_hash"),
            backend=raw_prov.get("backend", "jax"),
            runtime_target=RuntimeTarget(raw_prov.get("runtime_target", "cpu")),
            timestamp_utc=raw_prov.get("timestamp_utc"),
            config=dict(raw_prov.get("config", {})),
        )
        return SyntheticEEGDataset(
            ts=jnp.asarray(zf["ts"]),
            signals=jnp.asarray(zf["signals"]),
            clean_signals=jnp.asarray(zf["clean_signals"]),
            latent_states=jnp.asarray(zf["latent_states"]),
            regime_labels=tuple(manifest["regime_labels"]),
            trial_params=tuple(dict(p) for p in manifest["trial_params"]),
            disclaimer=str(manifest.get("disclaimer", NON_CLINICAL_DISCLAIMER)),
            diagnostics=dict(manifest.get("diagnostics", {})),
            metadata=prov,
        )
