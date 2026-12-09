"""Differentiable fractional ODE model wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.solvers import (
    AdaptiveForcingQuadrature,
    AdaptivePredictorCorrector,
    ImplicitPredictorCorrector,
    NonUniformPredictorCorrector,
    PredictorCorrector,
    SimulationResult,
    simulate,
)
from hpfracc.typing import DynamicsFn, PRNGKey, PyTree, StateTransform

_NN_CTX = "hpfracc.nn differentiable models"


@dataclass(frozen=True, slots=True)
class NeuralFODE:
    """Thin differentiable wrapper around a trainable FODE dynamics function.

    Parameters are explicit pytrees passed to ``simulate`` at call time. This
    keeps the v0.1 layer JAX-native without taking a dependency on a neural
    module framework before the core APIs stabilize.
    """

    dynamics: DynamicsFn
    solver: (
        PredictorCorrector
        | ImplicitPredictorCorrector
        | NonUniformPredictorCorrector
        | AdaptivePredictorCorrector
        | AdaptiveForcingQuadrature
    )
    observe: StateTransform | None = None

    def __call__(
        self,
        *,
        ts: PyTree,
        initial_state: PyTree,
        params: PyTree,
        rng_key: PRNGKey | None = None,
        inputs: PyTree | None = None,
    ) -> SimulationResult:
        """Simulate the model and optionally transform latent states."""

        result = simulate(
            model=self.dynamics,
            ts=ts,
            solver=self.solver,
            initial_state=initial_state,
            params=params,
            rng_key=rng_key,
            inputs=inputs,
        )
        if self.observe is None:
            return result
        return SimulationResult(
            ts=result.ts,
            latent_state=result.latent_state,
            observed=self.observe(result.latent_state),
            solver_info=result.solver_info,
            metadata=result.metadata,
        )


def mse_loss(predicted: Any, target: Any) -> Any:
    """Mean-squared error for JAX arrays or array-like values of matching shape."""

    jnp = get_jnp(_NN_CTX)
    pred_arr = jnp.asarray(predicted)
    target_arr = jnp.asarray(target)
    if pred_arr.shape != target_arr.shape:
        msg = (
            "Expected predicted and target arrays to have matching shapes; "
            f"got {pred_arr.shape} and {target_arr.shape}."
        )
        raise ValueError(msg)
    residual = pred_arr - target_arr
    return jnp.mean(residual**2)


def trajectory_mse(
    model: NeuralFODE,
    *,
    ts: PyTree,
    initial_state: PyTree,
    params: PyTree,
    target: PyTree,
    rng_key: PRNGKey | None = None,
    inputs: PyTree | None = None,
) -> Any:
    """Compute MSE between a fixed-grid model trajectory and a target trajectory."""

    result = model(
        ts=ts,
        initial_state=initial_state,
        params=params,
        rng_key=rng_key,
        inputs=inputs,
    )
    if (
        result.solver_info is not None
        and result.solver_info.diagnostics.get("grid") == "adaptive"
    ):
        raise ValueError(
            "trajectory_mse does not support padded adaptive-solver outputs "
            "directly; mask with solver_info.diagnostics['valid_mask'] or "
            "interpolate onto the target grid before calling mse_loss."
        )
    predicted = result.observed if result.observed is not None else result.latent_state
    return mse_loss(predicted, target)


def sgd_step(params: PyTree, grads: PyTree, *, learning_rate: float) -> PyTree:
    """Apply one SGD step to a pytree of parameters."""

    jax = get_jax(_NN_CTX)
    return jax.tree_util.tree_map(
        lambda param, grad: param - learning_rate * grad,
        params,
        grads,
    )
