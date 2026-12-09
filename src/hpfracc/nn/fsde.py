"""Experimental differentiable fractional SDE model wrappers."""

from __future__ import annotations

from dataclasses import dataclass

from hpfracc.prob.fsde import simulate_stochastic, simulate_stochastic_ensemble
from hpfracc.solvers import PredictorCorrector, SimulationResult
from hpfracc.typing import DynamicsFn, PRNGKey, PyTree, StateTransform


def _apply_observation(
    result: SimulationResult,
    observe: StateTransform | None,
) -> SimulationResult:
    if observe is None:
        return result
    return SimulationResult(
        ts=result.ts,
        latent_state=result.latent_state,
        observed=observe(result.latent_state),
        solver_info=result.solver_info,
        metadata=result.metadata,
    )


@dataclass(frozen=True, slots=True)
class NeuralFSDE:
    """Thin differentiable wrapper around an additive-noise Caputo FSDE.

    Parameters are explicit pytrees passed at call time, wrapping
    :func:`hpfracc.prob.simulate_stochastic` and
    :func:`hpfracc.prob.simulate_stochastic_ensemble`. The surface remains
    experimental and restricted to ``PredictorCorrector`` with ``order > 0.5``
    and ``weight_evaluation="direct"``.
    """

    drift: DynamicsFn
    diffusion: DynamicsFn
    solver: PredictorCorrector
    observe: StateTransform | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.solver, PredictorCorrector):
            msg = (
                "NeuralFSDE currently supports only PredictorCorrector "
                "(uniform grid, direct weights); "
                f"got {type(self.solver).__name__}."
            )
            raise TypeError(msg)

    def __call__(
        self,
        *,
        ts: PyTree,
        initial_state: PyTree,
        params: PyTree,
        rng_key: PRNGKey,
        inputs: PyTree | None = None,
    ) -> SimulationResult:
        """Simulate a single stochastic trajectory and optionally observe it."""

        result = simulate_stochastic(
            model=self.drift,
            diffusion=self.diffusion,
            ts=ts,
            solver=self.solver,
            initial_state=initial_state,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
        return _apply_observation(result, self.observe)

    def ensemble(
        self,
        *,
        ts: PyTree,
        initial_state: PyTree,
        params: PyTree,
        rng_key: PRNGKey,
        n_trajectories: int,
        inputs: PyTree | None = None,
    ) -> SimulationResult:
        """Simulate a batched stochastic ensemble across split PRNG keys."""

        result = simulate_stochastic_ensemble(
            model=self.drift,
            diffusion=self.diffusion,
            ts=ts,
            solver=self.solver,
            initial_state=initial_state,
            params=params,
            rng_key=rng_key,
            n_trajectories=n_trajectories,
            inputs=inputs,
        )
        return _apply_observation(result, self.observe)
