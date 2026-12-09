"""Experimental phantom-brain wrapper composing connectome, node, and EEG models."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER, _resolve_float_dtype
from hpfracc.brain.connectomes import Connectome
from hpfracc.brain.node_models import FractionalWilsonCowan
from hpfracc.config import Provenance, current_provenance
from hpfracc.observe.eeg import LinearLeadField
from hpfracc.observe.runner import ObservationResult
from hpfracc.observe.runner import run as run_observe
from hpfracc.prob._pytree import _export_pytree, _validate_finite_float
from hpfracc.prob.fsde import simulate_stochastic
from hpfracc.solvers import SimulationResult
from hpfracc.solvers import simulate as simulate_deterministic
from hpfracc.typing import ArrayLike, DynamicsFn, PRNGKey, PyTree

_PHANTOM_CTX = "hpfracc.brain.phantom"


def _serialize_simulation(result: SimulationResult) -> dict[str, Any]:
    return {
        "ts": _export_pytree(result.ts),
        "latent_state": _export_pytree(result.latent_state),
        "observed": _export_pytree(result.observed),
        "solver_info": (
            None
            if result.solver_info is None
            else _export_pytree(result.solver_info.to_dict())
        ),
        "metadata": result.metadata.to_dict(),
    }


@dataclass(frozen=True, slots=True)
class PhantomSimulationResult:
    """Combined latent simulation and optional sensor observation result."""

    simulation: SimulationResult
    observation: ObservationResult | None = None
    disclaimer: str = NON_CLINICAL_DISCLAIMER
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export with non-clinical provenance metadata."""

        return {
            "simulation": _serialize_simulation(self.simulation),
            "observation": (
                None if self.observation is None else self.observation.to_dict()
            ),
            "disclaimer": self.disclaimer,
            "diagnostics": _export_pytree(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PhantomBrain:
    """Experimental network wrapper composing connectome, node model, and sensor map."""

    connectome: Connectome
    node_model: FractionalWilsonCowan
    observation: LinearLeadField | None = None
    diffusion: DynamicsFn | None = None
    default_params: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.connectome, Connectome):
            msg = f"Expected Connectome, got {type(self.connectome).__name__}."
            raise TypeError(msg)
        if not isinstance(self.node_model, FractionalWilsonCowan):
            msg = (
                f"Expected FractionalWilsonCowan, got {type(self.node_model).__name__}."
            )
            raise TypeError(msg)
        if self.observation is not None:
            if not isinstance(self.observation, LinearLeadField):
                msg = (
                    "Expected LinearLeadField or None, got "
                    f"{type(self.observation).__name__}."
                )
                raise TypeError(msg)
            if self.observation.n_nodes != self.connectome.n_nodes:
                msg = (
                    f"Connectome n_nodes ({self.connectome.n_nodes}) does not match "
                    f"observation.n_nodes ({self.observation.n_nodes})."
                )
                raise ValueError(msg)
        if self.diffusion is not None and not callable(self.diffusion):
            raise TypeError(
                f"Expected callable diffusion, got {type(self.diffusion).__name__}."
            )

    def dynamics(
        self,
        t: ArrayLike,
        state: PyTree,
        params: PyTree | None,
        *,
        rng_key: PRNGKey | None = None,
        inputs: PyTree | None = None,
    ) -> Any:
        """Evaluate coupled network dynamics bound to ``self.connectome``."""

        merged: dict[str, Any] = {}
        if self.default_params is not None:
            merged.update(self.default_params)
        if isinstance(params, Mapping):
            merged.update(params)
        if "connectivity" not in merged or merged["connectivity"] is None:
            merged["connectivity"] = self.connectome.adjacency
        return self.node_model(t, state, merged, rng_key=rng_key, inputs=inputs)

    def initial_state(
        self,
        *,
        e0: float = 0.1,
        i0: float = 0.1,
        dtype: Any = None,
    ) -> Any:
        """Construct a uniform ``(n_nodes, 2)`` initial excitatory/inhibitory state."""

        e_init = _validate_finite_float(e0, name="e0")
        i_init = _validate_finite_float(i0, name="i0")
        jnp = get_jnp(_PHANTOM_CTX)
        work_dtype = _resolve_float_dtype(
            dtype, jnp=jnp, msg="Expected real numeric initial_state dtype."
        )
        n_nodes = int(self.connectome.n_nodes)
        e_vec = jnp.full((n_nodes,), e_init, dtype=work_dtype)
        i_vec = jnp.full((n_nodes,), i_init, dtype=work_dtype)
        return jnp.stack([e_vec, i_vec], axis=-1)

    def simulate(
        self,
        *,
        ts: PyTree,
        solver: Any,
        initial_state: PyTree | None = None,
        params: PyTree | None = None,
        rng_key: PRNGKey | None = None,
        inputs: PyTree | None = None,
        stochastic: bool = False,
        observe: bool = True,
        observation_mode: str = "deterministic",
        observation_noise_scale: float | None = None,
    ) -> PhantomSimulationResult:
        """Simulate latent brain dynamics and optionally project sensor observations."""

        if not isinstance(stochastic, bool):
            raise TypeError(f"Expected boolean stochastic flag, got {stochastic!r}.")
        if not isinstance(observe, bool):
            raise TypeError(f"Expected boolean observe flag, got {observe!r}.")
        if stochastic and self.diffusion is None:
            raise ValueError(
                "PhantomBrain.simulate(..., stochastic=True) requires diffusion."
            )
        if stochastic and rng_key is None:
            raise ValueError(
                "PhantomBrain.simulate(..., stochastic=True) requires rng_key."
            )

        y0 = self.initial_state() if initial_state is None else initial_state
        will_observe = observe and self.observation is not None
        need_obs_key = will_observe and observation_mode == "probabilistic"

        if stochastic and need_obs_key:
            jax = get_jax(_PHANTOM_CTX)
            sim_key, obs_key = jax.random.split(rng_key, 2)
        else:
            sim_key = rng_key
            obs_key = rng_key

        call_params = {} if params is None else params
        if stochastic:
            assert self.diffusion is not None and sim_key is not None
            sim_res = simulate_stochastic(
                model=self.dynamics,
                diffusion=self.diffusion,
                ts=ts,
                solver=solver,
                initial_state=y0,
                params=call_params,
                rng_key=sim_key,
                inputs=inputs,
            )
        else:
            sim_res = simulate_deterministic(
                model=self.dynamics,
                ts=ts,
                solver=solver,
                initial_state=y0,
                params=call_params,
                rng_key=sim_key,
                inputs=inputs,
            )

        obs_res: ObservationResult | None = None
        if will_observe:
            assert self.observation is not None
            obs_res = run_observe(
                sim_res,
                self.observation,
                mode=observation_mode,
                noise_scale=observation_noise_scale,
                rng_key=obs_key,
            )

        return PhantomSimulationResult(
            simulation=sim_res,
            observation=obs_res,
            disclaimer=NON_CLINICAL_DISCLAIMER,
            diagnostics={
                "n_nodes": int(self.connectome.n_nodes),
                "n_modules": int(self.connectome.n_modules),
                "spectral_radius": float(self.connectome.spectral_radius),
                "stochastic": stochastic,
                "observed": obs_res is not None,
                "observation_mode": observation_mode if obs_res is not None else None,
            },
            metadata=current_provenance(
                config={
                    "component": "PhantomBrain.simulate",
                    "n_nodes": int(self.connectome.n_nodes),
                    "stochastic": stochastic,
                    "observe": obs_res is not None,
                    "observation_mode": observation_mode,
                }
            ),
        )
