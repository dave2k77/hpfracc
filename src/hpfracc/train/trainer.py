"""Experimental JAX-native trainer for differentiable HPFRACC workflows."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from math import isfinite
from numbers import Integral
from typing import Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.config import Provenance, current_provenance
from hpfracc.train.callbacks import Callback, EarlyStopping, TrainStepInfo
from hpfracc.train.optimizers import (
    Optimizer,
    _tree_l2_norm,
    apply_updates,
    as_optimizer,
)
from hpfracc.typing import PRNGKey, PyTree

_TRAIN_CTX = "hpfracc.train.Trainer"


def _leaf_summary(params: PyTree) -> dict[str, Any]:
    jax, jnp = get_jax(_TRAIN_CTX), get_jnp(_TRAIN_CTX)
    leaves = jax.tree_util.tree_leaves(params)
    n_elements = 0
    dtypes: list[str] = []
    shapes: list[list[int]] = []
    for leaf in leaves:
        arr = jnp.asarray(leaf)
        n_elements += int(arr.size)
        dt_name = str(arr.dtype)
        if dt_name not in dtypes:
            dtypes.append(dt_name)
        shapes.append([int(dim) for dim in arr.shape])
    return {
        "n_leaves": len(leaves),
        "n_parameters": n_elements,
        "dtypes": dtypes,
        "shapes": shapes,
    }


@dataclass(frozen=True, slots=True)
class TrainResult:
    """Structured result returned by :meth:`Trainer.fit`."""

    params: PyTree
    opt_state: PyTree
    loss_history: tuple[float, ...]
    grad_norm_history: tuple[float, ...]
    best_params: PyTree
    best_loss: float | None
    best_step: int | None
    n_steps: int
    stopped_early: bool
    stop_reason: str | None
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Export scalar/list training histories and provenance cleanly to JSON."""

        return {
            "loss_history": [float(v) for v in self.loss_history],
            "grad_norm_history": [float(v) for v in self.grad_norm_history],
            "best_loss": None if self.best_loss is None else float(self.best_loss),
            "best_step": None if self.best_step is None else int(self.best_step),
            "n_steps": int(self.n_steps),
            "stopped_early": bool(self.stopped_early),
            "stop_reason": self.stop_reason,
            "warnings": list(self.warnings),
            "diagnostics": dict(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


class Trainer:
    """Minimal JIT-compiled optimization loop for pytree parameters.

    Supports deterministic objectives ``loss_fn(params)`` as well as stochastic
    objectives ``loss_fn(params, rng_key)`` when ``stochastic=True``.
    """

    def __init__(
        self,
        loss_fn: Callable[..., Any],
        optimizer: Optimizer | Any | None = None,
        *,
        jit: bool = True,
        stochastic: bool = False,
        callbacks: Sequence[Callback] = (),
    ) -> None:
        if not callable(loss_fn):
            raise TypeError(f"Expected callable loss_fn, got {type(loss_fn).__name__}.")
        if not isinstance(jit, bool):
            raise TypeError(f"Expected boolean jit flag, got {jit!r}.")
        if not isinstance(stochastic, bool):
            raise TypeError(f"Expected boolean stochastic flag, got {stochastic!r}.")
        self.loss_fn = loss_fn
        self.optimizer = as_optimizer(optimizer)
        self.jit = jit
        self.stochastic = stochastic
        self.callbacks = tuple(callbacks)
        self._step_fn: Callable[..., Any] | None = None

    def _get_step_fn(self) -> Callable[..., Any]:
        if self._step_fn is not None:
            return self._step_fn
        jax, jnp = get_jax(_TRAIN_CTX), get_jnp(_TRAIN_CTX)
        loss_fn = self.loss_fn
        opt = self.optimizer
        stochastic = self.stochastic

        def raw_step(
            params: PyTree,
            opt_state: PyTree,
            step_key: PRNGKey | None,
        ) -> tuple[PyTree, PyTree, Any, Any, Any]:
            if stochastic:
                loss_val, grads = jax.value_and_grad(lambda p: loss_fn(p, step_key))(
                    params
                )
            else:
                loss_val, grads = jax.value_and_grad(loss_fn)(params)
            grad_norm = _tree_l2_norm(grads)
            updates, next_opt_state = opt.update(grads, opt_state, params)
            next_params = apply_updates(params, updates)
            next_leaves = jax.tree_util.tree_leaves(next_params)
            if next_leaves:
                next_finite = jnp.all(
                    jnp.asarray(
                        [
                            jnp.all(jnp.isfinite(jnp.asarray(leaf)))
                            for leaf in next_leaves
                        ]
                    )
                )
            else:
                next_finite = jnp.asarray(True)
            return next_params, next_opt_state, loss_val, grad_norm, next_finite

        self._step_fn = jax.jit(raw_step) if self.jit else raw_step
        return self._step_fn

    def fit(
        self,
        init_params: PyTree,
        *,
        n_steps: int,
        rng_key: PRNGKey | None = None,
        opt_state: PyTree | None = None,
    ) -> TrainResult:
        """Optimize ``init_params`` for at most ``n_steps`` updates."""

        if (
            isinstance(n_steps, bool)
            or not isinstance(n_steps, Integral)
            or int(n_steps) < 1
        ):
            raise ValueError(f"Expected positive integer n_steps, got {n_steps!r}.")
        if self.stochastic and rng_key is None:
            raise ValueError("Trainer(..., stochastic=True) requires rng_key in fit().")

        jax = get_jax(_TRAIN_CTX)
        steps_budget = int(n_steps)
        step_fn = self._get_step_fn()

        params = init_params
        cur_opt_state = self.optimizer.init(params) if opt_state is None else opt_state

        last_finite_params = params
        last_finite_opt_state = cur_opt_state
        best_params = params
        best_loss: float | None = None
        best_step: int | None = None
        loss_history: list[float] = []
        grad_norm_history: list[float] = []
        warnings_list: list[str] = []
        stopped_early = False
        stop_reason: str | None = None
        restore_best_on_stop = False

        for cb in self.callbacks:
            cb.on_train_start(params, cur_opt_state)

        for step_idx in range(1, steps_budget + 1):
            step_key = (
                jax.random.fold_in(rng_key, step_idx - 1)
                if self.stochastic and rng_key is not None
                else None
            )
            next_params, next_opt_state, loss_val, grad_norm_val, next_finite_val = (
                step_fn(params, cur_opt_state, step_key)
            )
            loss_scalar = float(loss_val)
            gnorm_scalar = float(grad_norm_val)
            finite = (
                isfinite(loss_scalar)
                and isfinite(gnorm_scalar)
                and bool(next_finite_val)
            )
            loss_history.append(loss_scalar)
            grad_norm_history.append(gnorm_scalar)

            if finite:
                last_finite_params = next_params
                last_finite_opt_state = next_opt_state
                if best_loss is None or loss_scalar < best_loss:
                    best_loss = loss_scalar
                    best_step = step_idx
                    best_params = params
                info_params = next_params
                info_opt_state = next_opt_state
                evaluated_params = params
            else:
                warnings_list.append(
                    f"Non-finite objective/gradient encountered at step {step_idx}; "
                    "restored last finite parameters."
                )
                info_params = last_finite_params
                info_opt_state = last_finite_opt_state
                evaluated_params = last_finite_params

            info = TrainStepInfo(
                step=step_idx,
                loss=loss_scalar,
                grad_norm=gnorm_scalar,
                params=info_params,
                finite=finite,
                opt_state=info_opt_state,
                evaluated_params=evaluated_params,
            )

            cb_requested_stop = False
            for cb in self.callbacks:
                requested = cb.on_step_end(info)
                if requested:
                    cb_requested_stop = True
                    if isinstance(cb, EarlyStopping) and cb.restore_best:
                        restore_best_on_stop = True

            if not finite:
                params = last_finite_params
                cur_opt_state = last_finite_opt_state
                stopped_early = True
                stop_reason = "nonfinite"
                break

            params = next_params
            cur_opt_state = next_opt_state

            if cb_requested_stop:
                stopped_early = True
                stop_reason = "callback"
                for cb in self.callbacks:
                    if isinstance(cb, EarlyStopping) and cb.stopped_step == step_idx:
                        stop_reason = "early_stopping"
                        break
                if restore_best_on_stop:
                    params = best_params
                break

        final_result = TrainResult(
            params=params,
            opt_state=cur_opt_state,
            loss_history=tuple(loss_history),
            grad_norm_history=tuple(grad_norm_history),
            best_params=best_params,
            best_loss=best_loss,
            best_step=best_step,
            n_steps=len(loss_history),
            stopped_early=stopped_early,
            stop_reason=stop_reason,
            warnings=tuple(warnings_list),
            diagnostics={
                "optimizer": self.optimizer.name,
                "jit": self.jit,
                "stochastic": self.stochastic,
                "parameter_summary": _leaf_summary(params),
            },
            metadata=current_provenance(
                config={
                    "optimizer": self.optimizer.name,
                    "jit": self.jit,
                    "stochastic": self.stochastic,
                }
            ),
        )
        for cb in self.callbacks:
            cb.on_train_end(final_result)
        return final_result
