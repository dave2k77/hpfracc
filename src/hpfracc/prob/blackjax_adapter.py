"""Optional pure-JAX BlackJAX adapter and MCMC sampling bridge for hp.prob."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from hpfracc._backend import get_jax, get_jnp, is_tracer_conversion_error
from hpfracc.config import current_provenance
from hpfracc.prob._pytree import _validate_finite_float, _validate_positive_int
from hpfracc.prob.mcmc import MCMCResult, effective_sample_size, split_rhat
from hpfracc.typing import PRNGKey, PyTree

_BJX_CTX = "hpfracc.prob BlackJAX adapter"


def as_blackjax_logdensity(
    log_prob_fn: Callable[[PyTree], Any],
    *,
    allow_infinite_variance: bool = False,
    tail_index: Any | None = None,
) -> Callable[[PyTree], Any]:
    """Wrap a JAX log-probability callable into a BlackJAX-ready ``logdensity_fn``.

    Preserves pytree signatures directly compatible with ``blackjax.nuts`` or
    ``blackjax.window_adaptation`` while coercing ``NaN`` or ``+inf`` log-density
    evaluations to ``-inf`` so geometric leapfrog proposals reject cleanly.

    By default, guards against accidentally passing uncalibrated infinite-variance
    ``tail_index < 2`` models to gradient-based samplers without explicit opt-in
    (Programme v6.0 Section 15).
    """

    if not callable(log_prob_fn):
        raise TypeError(
            f"Expected callable log_prob_fn, got {type(log_prob_fn).__name__}."
        )

    if tail_index is not None and not allow_infinite_variance:
        try:
            alpha_f = float(tail_index)
        except (TypeError, ValueError) as exc:
            if not is_tracer_conversion_error(exc):
                raise ValueError(
                    f"Expected numeric tail_index, got {tail_index!r}."
                ) from exc
        else:
            if not math.isfinite(alpha_f) or not 1.0 < alpha_f <= 2.0:
                raise ValueError(f"Expected tail_index in (1, 2], got {tail_index!r}.")
            if alpha_f < 2.0:
                raise ValueError(
                    "Gradient/Hessian MCMC on infinite-variance (tail_index < 2) "
                    "likelihoods requires either a calibrated bounded/composite "
                    "discrepancy posterior or explicit opt-in via "
                    "allow_infinite_variance=True."
                )

    def logdensity_fn(position: PyTree) -> Any:
        jnp = get_jnp(_BJX_CTX)
        raw = jnp.asarray(log_prob_fn(position))
        if raw.ndim != 0:
            raise ValueError(
                f"Expected scalar log-density output, got shape {raw.shape}."
            )
        work_dtype = jnp.result_type(raw.dtype, float)
        scalar = jnp.asarray(raw, dtype=work_dtype)
        neg_inf = jnp.asarray(-jnp.inf, dtype=work_dtype)
        return jnp.where(jnp.isfinite(scalar), scalar, neg_inf)

    return logdensity_fn


def sample_blackjax_nuts(
    logdensity_fn: Callable[[PyTree], Any],
    initial_position: PyTree,
    *,
    rng_key: PRNGKey,
    num_warmup: int = 200,
    num_samples: int = 200,
    num_chains: int = 2,
    target_acceptance_rate: float = 0.8,
) -> MCMCResult:
    """Run windowed-adapted BlackJAX NUTS lazily and return an :class:`MCMCResult`.

    Requires the optional ``blackjax`` package at runtime; keeps core
    ``hpfracc`` free of extra hard dependencies.
    """

    try:
        import blackjax
    except ModuleNotFoundError as exc:
        raise ImportError(
            "sample_blackjax_nuts requires the optional 'blackjax' package. "
            "Install blackjax (e.g. `pip install blackjax`) or use the built-in "
            "pure-JAX hp.prob.sample_hmc / hp.prob.fit_vi routines."
        ) from exc

    warmup_n = _validate_positive_int(num_warmup, name="num_warmup")
    samples_n = _validate_positive_int(num_samples, name="num_samples")
    chains_n = _validate_positive_int(num_chains, name="num_chains")
    target_acc = _validate_finite_float(
        target_acceptance_rate, name="target_acceptance_rate", unit_open=True
    )

    jax, jnp = get_jax(_BJX_CTX), get_jnp(_BJX_CTX)
    wrapped = as_blackjax_logdensity(logdensity_fn)

    def run_single_chain(chain_key: PRNGKey) -> tuple[PyTree, Any, Any, Any, Any]:
        k_warm, k_sample = jax.random.split(chain_key)
        warmup = blackjax.window_adaptation(
            blackjax.nuts, wrapped, target_acceptance_rate=target_acc
        )
        (last_state, kernel_params), _ = warmup.run(
            k_warm, initial_position, num_steps=warmup_n
        )
        kernel = blackjax.nuts(wrapped, **kernel_params).step

        def one_step(state: Any, key: PRNGKey) -> tuple[Any, tuple[Any, Any, Any, Any]]:
            next_state, info = kernel(key, state)
            return next_state, (
                next_state.position,
                next_state.logdensity,
                info.acceptance_rate,
                info.is_divergent,
            )

        keys = jax.random.split(k_sample, samples_n)
        _, (pos_seq, lp_seq, acc_seq, div_seq) = jax.lax.scan(
            one_step, last_state, keys
        )
        step_size = jnp.asarray(kernel_params["step_size"])
        return pos_seq, lp_seq, acc_seq, div_seq, step_size

    chain_keys = jax.random.split(rng_key, chains_n)
    positions, log_probs, acc_rates, divergences, step_sizes = jax.vmap(
        run_single_chain
    )(chain_keys)

    accept_rate = float(jnp.mean(acc_rates))
    n_divergences = int(jnp.sum(divergences))
    step_size = float(jnp.mean(step_sizes))
    rhat_tree = split_rhat(positions) if chains_n >= 2 and samples_n >= 4 else None
    ess_tree = effective_sample_size(positions) if samples_n >= 4 else None

    return MCMCResult(
        samples=positions,
        log_probs=log_probs,
        accept_rate=accept_rate,
        step_size=step_size,
        n_divergences=n_divergences,
        rhat=rhat_tree,
        ess=ess_tree,
        warnings=(),
        diagnostics={
            "sampler": "blackjax_nuts",
            "n_chains": chains_n,
            "n_samples": samples_n,
            "n_warmup": warmup_n,
        },
        metadata=current_provenance(
            config={
                "method": "blackjax_nuts",
                "n_chains": chains_n,
                "n_samples": samples_n,
                "n_warmup": warmup_n,
                "target_acceptance_rate": target_acc,
            }
        ),
    )
