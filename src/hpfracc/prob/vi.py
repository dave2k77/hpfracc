"""Experimental JAX-native mean-field variational inference utilities."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.config import Provenance, current_provenance
from hpfracc.prob._pytree import (
    _export_pytree,
    _ravel_real_pytree,
    _validate_finite_float,
    _validate_positive_int,
)
from hpfracc.typing import PRNGKey, PyTree

if TYPE_CHECKING:
    from hpfracc.train.optimizers import Optimizer

_VI_CTX = "hpfracc.prob variational inference"
_LOG_SCALE_MIN = -15.0
_LOG_SCALE_MAX = 10.0


@dataclass(frozen=True, slots=True)
class VIResult:
    """Structured result returned by :func:`fit_vi`."""

    loc: PyTree
    scale: PyTree
    log_scale: PyTree
    elbo_history: tuple[float, ...]
    samples: PyTree
    n_steps: int
    stopped_early: bool
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of variational parameters and history."""

        return {
            "loc": _export_pytree(self.loc),
            "scale": _export_pytree(self.scale),
            "log_scale": _export_pytree(self.log_scale),
            "elbo_history": [float(v) for v in self.elbo_history],
            "samples": _export_pytree(self.samples),
            "n_steps": int(self.n_steps),
            "stopped_early": bool(self.stopped_early),
            "warnings": list(self.warnings),
            "diagnostics": _export_pytree(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


def sample_vi(
    result: VIResult,
    *,
    rng_key: PRNGKey,
    n_samples: int,
) -> PyTree:
    """Draw independent posterior samples from a fitted mean-field :class:`VIResult`."""

    if not isinstance(result, VIResult):
        raise TypeError(f"Expected VIResult, got {type(result).__name__}.")
    count = _validate_positive_int(n_samples, name="n_samples")
    jax, jnp = get_jax(_VI_CTX), get_jnp(_VI_CTX)
    loc_flat, unravel = _ravel_real_pytree(result.loc, ctx=_VI_CTX)
    scale_flat, _ = _ravel_real_pytree(result.scale, ctx=_VI_CTX)
    if loc_flat.shape != scale_flat.shape:
        raise ValueError(
            "Expected loc and scale pytrees to have matching flattened sizes."
        )
    work_dtype = loc_flat.dtype
    scale_typed = jnp.asarray(scale_flat, dtype=work_dtype)
    eps = jax.random.normal(rng_key, (count, int(loc_flat.shape[0])), dtype=work_dtype)
    flat_draws = loc_flat[None, :] + scale_typed[None, :] * eps
    return jax.vmap(unravel)(flat_draws)


def fit_vi(
    log_prob_fn: Callable[[PyTree], Any],
    init_params: PyTree,
    *,
    rng_key: PRNGKey,
    n_steps: int = 500,
    n_mc_samples: int = 8,
    n_posterior_samples: int = 256,
    learning_rate: float = 2e-2,
    init_log_scale: float = -1.0,
    optimizer: Optimizer | Any | None = None,
    jit: bool = True,
) -> VIResult:
    """Fit a diagonal Gaussian variational posterior by maximizing the ELBO."""

    if not callable(log_prob_fn):
        raise TypeError(
            f"Expected callable log_prob_fn, got {type(log_prob_fn).__name__}."
        )
    steps = _validate_positive_int(n_steps, name="n_steps")
    mc_samples = _validate_positive_int(n_mc_samples, name="n_mc_samples")
    post_samples = _validate_positive_int(
        n_posterior_samples, name="n_posterior_samples"
    )
    lr = _validate_finite_float(learning_rate, name="learning_rate", positive=True)
    init_ls = _validate_finite_float(init_log_scale, name="init_log_scale")
    if not isinstance(jit, bool):
        raise TypeError(f"Expected boolean jit flag, got {jit!r}.")

    from hpfracc.train import Trainer, adam, as_optimizer

    opt = as_optimizer(optimizer) if optimizer is not None else adam(lr)
    jax, jnp = get_jax(_VI_CTX), get_jnp(_VI_CTX)
    flat_init, unravel = _ravel_real_pytree(init_params, ctx=_VI_CTX)
    dim = int(flat_init.shape[0])
    work_dtype = flat_init.dtype

    min_ls = jnp.asarray(_LOG_SCALE_MIN, dtype=work_dtype)
    max_ls = jnp.asarray(_LOG_SCALE_MAX, dtype=work_dtype)
    entropy_const = jnp.asarray(
        0.5 * dim * (1.0 + math.log(2.0 * math.pi)),
        dtype=work_dtype,
    )

    def _draw_eps(step_key: PRNGKey) -> Any:
        if mc_samples % 2 == 0:
            half = jax.random.normal(step_key, (mc_samples // 2, dim), dtype=work_dtype)
            return jnp.concatenate([half, -half], axis=0)
        return jax.random.normal(step_key, (mc_samples, dim), dtype=work_dtype)

    def neg_elbo_fn(var_params: dict[str, Any], step_key: PRNGKey) -> Any:
        loc = var_params["loc"]
        log_scale = jnp.clip(var_params["log_scale"], min_ls, max_ls)
        scale = jnp.exp(log_scale)
        eps = _draw_eps(step_key)
        z = loc[None, :] + scale[None, :] * eps

        def _eval_one(flat_z: Any) -> Any:
            val = jnp.asarray(log_prob_fn(unravel(flat_z)), dtype=work_dtype)
            if val.ndim != 0:
                msg = (
                    "Expected log_prob_fn(params) to return a scalar; "
                    f"got shape {val.shape}."
                )
                raise ValueError(msg)
            return val

        log_probs = jax.vmap(_eval_one)(z)
        entropy = entropy_const + jnp.sum(log_scale)
        return -(jnp.mean(log_probs) + entropy)

    fit_key, sample_key = jax.random.split(rng_key, 2)
    var_init = {
        "loc": flat_init,
        "log_scale": jnp.full((dim,), init_ls, dtype=work_dtype),
    }
    trainer = Trainer(neg_elbo_fn, optimizer=opt, jit=jit, stochastic=True)
    train_res = trainer.fit(var_init, n_steps=steps, rng_key=fit_key)

    final_loc = train_res.params["loc"]
    final_log_scale = jnp.clip(train_res.params["log_scale"], min_ls, max_ls)
    final_scale = jnp.exp(final_log_scale)
    elbo_history = tuple(-float(loss) for loss in train_res.loss_history)

    eps_post = jax.random.normal(sample_key, (post_samples, dim), dtype=work_dtype)
    flat_draws = final_loc[None, :] + final_scale[None, :] * eps_post
    samples = jax.vmap(unravel)(flat_draws)

    return VIResult(
        loc=unravel(final_loc),
        scale=unravel(final_scale),
        log_scale=unravel(final_log_scale),
        elbo_history=elbo_history,
        samples=samples,
        n_steps=int(train_res.n_steps),
        stopped_early=bool(train_res.stopped_early),
        warnings=tuple(train_res.warnings),
        diagnostics={
            "dim": dim,
            "n_mc_samples": mc_samples,
            "n_posterior_samples": post_samples,
            "antithetic": mc_samples % 2 == 0,
            "final_elbo": elbo_history[-1] if elbo_history else None,
            "optimizer": opt.name,
            "stop_reason": train_res.stop_reason,
            "dtype": str(work_dtype),
        },
        metadata=current_provenance(
            config={
                "method": "mean_field_gaussian_vi",
                "n_steps": steps,
                "n_mc_samples": mc_samples,
                "n_posterior_samples": post_samples,
                "optimizer": opt.name,
                "jit": jit,
            }
        ),
    )
