"""Experimental JAX-native Hamiltonian Monte Carlo sampler and diagnostics."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from hpfracc._backend import get_jax, get_jnp
from hpfracc.config import Provenance, current_provenance
from hpfracc.prob._pytree import (
    _export_pytree,
    _ravel_real_pytree,
    _split_key_grid,
    _validate_finite_float,
    _validate_nonnegative_int,
    _validate_positive_int,
)
from hpfracc.typing import PRNGKey, PyTree

_MCMC_CTX = "hpfracc.prob MCMC sampling"
_LOG_EPS_MIN = math.log(1e-5)
_LOG_EPS_MAX = math.log(2.0)


@dataclass(frozen=True, slots=True)
class MCMCResult:
    """Structured result returned by :class:`HMCSampler` and :func:`sample_hmc`."""

    samples: PyTree
    log_probs: Any
    accept_rate: float
    step_size: float
    n_divergences: int
    rhat: PyTree | None
    ess: PyTree | None
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of chains, diagnostics, and provenance."""

        return {
            "samples": _export_pytree(self.samples),
            "log_probs": _export_pytree(self.log_probs),
            "accept_rate": float(self.accept_rate),
            "step_size": float(self.step_size),
            "n_divergences": int(self.n_divergences),
            "rhat": _export_pytree(self.rhat),
            "ess": _export_pytree(self.ess),
            "warnings": list(self.warnings),
            "diagnostics": _export_pytree(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


def _validate_chain_tree(samples: PyTree, *, ctx: str) -> tuple[list[Any], Any]:
    jax, jnp = get_jax(ctx), get_jnp(ctx)
    leaves, treedef = jax.tree_util.tree_flatten(samples)
    if not leaves:
        raise ValueError(f"Expected non-empty chain pytree for {ctx}.")
    arrays = [jnp.asarray(leaf) for leaf in leaves]
    leading = arrays[0].shape[:2]
    for arr in arrays:
        if arr.ndim < 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            msg = (
                f"Expected MCMC chain shape (n_chains, n_samples, ...) in {ctx}; "
                f"got {arr.shape}."
            )
            raise ValueError(msg)
        if arr.shape[:2] != leading:
            msg = (
                "Expected all MCMC sample leaves to share (n_chains, n_samples); "
                f"got {arr.shape[:2]} vs {leading}."
            )
            raise ValueError(msg)
    return arrays, treedef


def flatten_chains(samples: PyTree) -> PyTree:
    """Flatten leading ``(n_chains, n_samples, ...)`` axes to ``(n_total, ...)``."""

    jax = get_jax(_MCMC_CTX)
    arrays, treedef = _validate_chain_tree(samples, ctx="flatten_chains")
    flat_leaves = [arr.reshape((-1, *arr.shape[2:])) for arr in arrays]
    return jax.tree_util.tree_unflatten(treedef, flat_leaves)


def _split_rhat_leaf(arr: Any) -> Any:
    jnp = get_jnp(_MCMC_CTX)
    work_dtype = jnp.result_type(arr.real.dtype, float)
    n_chains, n_samples = int(arr.shape[0]), int(arr.shape[1])
    trail = arr.shape[2:]
    if n_chains < 2 or n_samples < 4:
        return jnp.full(trail, jnp.nan, dtype=work_dtype)

    half = n_samples // 2
    n_split = 2 * n_chains
    split = arr[:, : 2 * half, ...].reshape((n_split, half, *trail)).astype(work_dtype)
    chain_means = jnp.mean(split, axis=1)
    chain_vars = jnp.var(split, axis=1, ddof=1)
    within = jnp.mean(chain_vars, axis=0)
    between = jnp.asarray(float(half), dtype=work_dtype) * jnp.var(
        chain_means, axis=0, ddof=1
    )
    var_hat = (
        jnp.asarray((half - 1.0) / half, dtype=work_dtype) * within
        + jnp.asarray(1.0 / half, dtype=work_dtype) * between
    )
    zero = jnp.asarray(0.0, dtype=work_dtype)
    one = jnp.asarray(1.0, dtype=work_dtype)
    safe_within = jnp.where(within > zero, within, one)
    ratio = jnp.sqrt(jnp.maximum(var_hat / safe_within, zero))
    rhat_zero_w = jnp.where(between > zero, jnp.asarray(jnp.inf, dtype=work_dtype), one)
    rhat = jnp.where(within > zero, ratio, rhat_zero_w)
    valid = jnp.isfinite(within) & jnp.isfinite(between)
    return jnp.where(valid, rhat, jnp.asarray(jnp.nan, dtype=work_dtype))


def split_rhat(samples: PyTree) -> PyTree:
    """Compute Gelman-Rubin split-Rhat per leaf over ``(n_chains, n_samples, ...)``."""

    jax = get_jax(_MCMC_CTX)
    arrays, treedef = _validate_chain_tree(samples, ctx="split_rhat")
    return jax.tree_util.tree_unflatten(
        treedef, [_split_rhat_leaf(arr) for arr in arrays]
    )


def _ess_leaf(arr: Any) -> Any:
    jax, jnp = get_jax(_MCMC_CTX), get_jnp(_MCMC_CTX)
    work_dtype = jnp.result_type(arr.real.dtype, float)
    n_chains, n_samples = int(arr.shape[0]), int(arr.shape[1])
    trail = arr.shape[2:]
    if n_samples < 4:
        return jnp.full(trail, jnp.nan, dtype=work_dtype)

    half = n_samples // 2
    n_split = 2 * n_chains
    total_draws = float(n_split * half)
    split = arr[:, : 2 * half, ...].reshape((n_split, half, -1)).astype(work_dtype)
    if split.shape[-1] == 0:
        return jnp.empty(trail, dtype=work_dtype)

    centered = split - jnp.mean(split, axis=1, keepdims=True)
    n_fft = 2 * half
    freq = jnp.fft.rfft(centered, n=n_fft, axis=1)
    acov_biased = jnp.fft.irfft(freq * jnp.conj(freq), n=n_fft, axis=1)[:, :half, :]
    acov_biased = jnp.real(acov_biased) / jnp.asarray(float(half), dtype=work_dtype)

    chain_vars = jnp.var(split, axis=1, ddof=1)
    within = jnp.mean(chain_vars, axis=0)
    chain_means = jnp.mean(split, axis=1)
    between = (
        jnp.asarray(float(half), dtype=work_dtype)
        * jnp.var(chain_means, axis=0, ddof=1)
        if n_split >= 2
        else jnp.zeros_like(within)
    )
    var_plus = (
        jnp.asarray((half - 1.0) / half, dtype=work_dtype) * within
        + jnp.asarray(1.0 / half, dtype=work_dtype) * between
    )

    zero = jnp.asarray(0.0, dtype=work_dtype)
    one = jnp.asarray(1.0, dtype=work_dtype)
    lag0 = acov_biased[:, 0:1, :]
    positive_lag0 = lag0 > zero
    safe_lag0 = jnp.where(positive_lag0, lag0, one)
    corr_chains = jnp.where(positive_lag0, acov_biased / safe_lag0, zero)
    mean_acov = jnp.mean(chain_vars[:, None, :] * corr_chains, axis=0)
    safe_vp = jnp.where(var_plus > zero, var_plus, one)
    rho = (
        jnp.asarray(1.0, dtype=work_dtype)
        - (within[None, :] - mean_acov) / safe_vp[None, :]
    )
    rho = rho.at[0].set(one)

    n_pairs = half // 2
    if n_pairs < 1:
        return jnp.full(trail, jnp.nan, dtype=work_dtype)

    even = rho[0 : 2 * n_pairs : 2]
    odd = rho[1 : 2 * n_pairs : 2]
    pairs = even + odd  # shape (n_pairs, n_elem)

    # Geyer initial positive + monotone sequence across k = 1 .. n_pairs - 1.
    def _scan_pairs(
        carry: tuple[Any, Any, Any], p_k: Any
    ) -> tuple[tuple[Any, Any, Any], Any]:
        prev_p, active, sum_p = carry
        is_pos = active & (p_k > zero)
        capped = jnp.minimum(p_k, prev_p)
        new_sum = jnp.where(is_pos, sum_p + capped, sum_p)
        new_prev = jnp.where(is_pos, capped, prev_p)
        return (new_prev, is_pos, new_sum), None

    init_sum = pairs[0]
    if n_pairs > 1:
        init_carry = (pairs[0], pairs[0] > zero, init_sum)
        (_, _, total_pair_sum), _ = jax.lax.scan(_scan_pairs, init_carry, pairs[1:])
    else:
        total_pair_sum = init_sum

    tau = (
        jnp.asarray(-1.0, dtype=work_dtype)
        + jnp.asarray(2.0, dtype=work_dtype) * total_pair_sum
    )
    tau = jnp.maximum(tau, one)
    ess = jnp.asarray(total_draws, dtype=work_dtype) / tau
    ess = jnp.clip(ess, one, jnp.asarray(total_draws, dtype=work_dtype))
    valid = jnp.isfinite(var_plus) & (var_plus > zero)
    ess_out = jnp.where(valid, ess, jnp.asarray(jnp.nan, dtype=work_dtype))
    return ess_out.reshape(trail)


def effective_sample_size(samples: PyTree) -> PyTree:
    """Compute multi-chain FFT/Geyer effective sample size per leaf."""

    jax = get_jax(_MCMC_CTX)
    arrays, treedef = _validate_chain_tree(samples, ctx="effective_sample_size")
    return jax.tree_util.tree_unflatten(treedef, [_ess_leaf(arr) for arr in arrays])


def _max_finite_tree_value(tree: PyTree | None) -> float | None:
    if tree is None:
        return None
    import numpy as np

    jax = get_jax(_MCMC_CTX)
    max_val: float | None = None
    for leaf in jax.tree_util.tree_leaves(tree):
        arr = np.asarray(leaf, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size:
            cur = float(np.max(finite))
            max_val = cur if max_val is None else max(max_val, cur)
    return max_val


class HMCSampler:
    """Reusable JAX-native Hamiltonian Monte Carlo sampler with dual averaging."""

    def __init__(
        self,
        log_prob_fn: Callable[..., Any],
        *,
        step_size: float = 0.1,
        n_leapfrog: int = 5,
        target_accept: float = 0.75,
        adapt_step_size: bool = True,
        jit: bool = True,
        has_context: bool = False,
    ) -> None:
        if not callable(log_prob_fn):
            raise TypeError(
                f"Expected callable log_prob_fn, got {type(log_prob_fn).__name__}."
            )
        self.log_prob_fn = log_prob_fn
        self.step_size = _validate_finite_float(
            step_size, name="step_size", positive=True
        )
        self.n_leapfrog = _validate_positive_int(n_leapfrog, name="n_leapfrog")
        self.target_accept = _validate_finite_float(
            target_accept, name="target_accept", unit_open=True
        )
        if not isinstance(adapt_step_size, bool):
            raise TypeError(
                f"Expected boolean adapt_step_size, got {adapt_step_size!r}."
            )
        if not isinstance(jit, bool):
            raise TypeError(f"Expected boolean jit, got {jit!r}.")
        if not isinstance(has_context, bool):
            raise TypeError(f"Expected boolean has_context, got {has_context!r}.")
        self.adapt_step_size = adapt_step_size
        self.jit = jit
        self.has_context = has_context
        self._compiled_kernels: dict[tuple[Any, ...], Callable[..., Any]] = {}

    def _get_or_compile_runner(
        self,
        *,
        unravel: Any,
        cache_key: tuple[Any, ...],
        dim: int,
        work_dtype: Any,
        n_warmup: int,
        n_samples: int,
        n_chains: int,
        thin: int,
    ) -> Callable[..., Any]:
        cached = self._compiled_kernels.get(cache_key)
        if cached is not None:
            return cached

        jax, jnp = get_jax(_MCMC_CTX), get_jnp(_MCMC_CTX)
        log_prob_fn = self.log_prob_fn
        has_context = self.has_context
        n_leapfrog = self.n_leapfrog
        init_step = float(self.step_size)
        target_acc = float(self.target_accept)
        adapt = self.adapt_step_size

        def _flat_lp(z: Any, context: Any) -> Any:
            params_tree = unravel(z)
            raw = (
                log_prob_fn(params_tree, context)
                if has_context
                else log_prob_fn(params_tree)
            )
            val = jnp.asarray(raw, dtype=work_dtype)
            if val.ndim != 0:
                msg = f"Expected log_prob_fn to return a scalar; got shape {val.shape}."
                raise ValueError(msg)
            return val

        def _run_chain(init_q: Any, chain_key: PRNGKey, context: Any) -> Any:
            lp_and_grad = jax.value_and_grad(lambda z: _flat_lp(z, context))
            q0 = jnp.asarray(init_q, dtype=work_dtype)
            lp0, grad0 = lp_and_grad(q0)

            half = jnp.asarray(0.5, dtype=work_dtype)
            zero = jnp.asarray(0.0, dtype=work_dtype)
            log_alpha_floor = jnp.asarray(-100.0, dtype=work_dtype)
            div_threshold = jnp.asarray(1000.0, dtype=work_dtype)

            def _hmc_step(
                q: Any, lp: Any, grad: Any, eps: Any, key: PRNGKey
            ) -> tuple[Any, Any, Any, Any, Any, Any]:
                mom_key, acc_key = jax.random.split(key, 2)
                p0 = jax.random.normal(mom_key, (dim,), dtype=work_dtype)
                k0 = half * jnp.sum(p0 * p0)

                def _leapfrog_body(
                    lf_state: tuple[Any, Any, Any, Any], _: Any
                ) -> tuple[tuple[Any, Any, Any, Any], None]:
                    qi, pi, _, gi = lf_state
                    p_half = pi + half * eps * gi
                    q_next = qi + eps * p_half
                    lp_next, g_next = lp_and_grad(q_next)
                    p_next = p_half + half * eps * g_next
                    return (q_next, p_next, lp_next, g_next), None

                (q_prop, p_prop, lp_prop, g_prop), _ = jax.lax.scan(
                    _leapfrog_body, (q, p0, lp, grad), None, length=n_leapfrog
                )
                k_prop = half * jnp.sum(p_prop * p_prop)
                finite_prop = (
                    jnp.isfinite(lp_prop)
                    & jnp.all(jnp.isfinite(q_prop))
                    & jnp.all(jnp.isfinite(g_prop))
                    & jnp.all(jnp.isfinite(p_prop))
                )
                raw_log_alpha = (lp_prop - k_prop) - (lp - k0)
                divergent = (~finite_prop) | (jnp.abs(raw_log_alpha) > div_threshold)
                bounded_log_alpha = jnp.where(
                    finite_prop,
                    jnp.maximum(jnp.minimum(zero, raw_log_alpha), log_alpha_floor),
                    log_alpha_floor,
                )
                accept_prob = jnp.where(divergent, zero, jnp.exp(bounded_log_alpha))
                u = jax.random.uniform(acc_key, (), dtype=work_dtype)
                accepted = (~divergent) & (u < accept_prob)
                q_out = jnp.where(accepted, q_prop, q)
                lp_out = jnp.where(accepted, lp_prop, lp)
                grad_out = jnp.where(accepted, g_prop, grad)
                return q_out, lp_out, grad_out, accept_prob, accepted, divergent

            warm_key, sample_key = jax.random.split(chain_key, 2)
            init_log_eps = jnp.asarray(math.log(init_step), dtype=work_dtype)
            mu = jnp.asarray(math.log(10.0 * init_step), dtype=work_dtype)
            log_eps_min = jnp.asarray(_LOG_EPS_MIN, dtype=work_dtype)
            log_eps_max = jnp.asarray(_LOG_EPS_MAX, dtype=work_dtype)
            target_t = jnp.asarray(target_acc, dtype=work_dtype)
            gamma = jnp.asarray(0.05, dtype=work_dtype)
            t0 = jnp.asarray(10.0, dtype=work_dtype)
            kappa = jnp.asarray(0.75, dtype=work_dtype)

            if n_warmup > 0:
                warm_keys = jax.random.split(warm_key, n_warmup)

                def _warmup_body(
                    carry: tuple[Any, Any, Any, Any, Any, Any],
                    step_info: tuple[Any, PRNGKey],
                ) -> tuple[tuple[Any, Any, Any, Any, Any, Any], None]:
                    step_idx_raw, w_key = step_info
                    q, lp, grad, log_eps, log_eps_bar, h_bar = carry
                    eps = jnp.exp(log_eps)
                    q_n, lp_n, g_n, acc_p, _, _ = _hmc_step(q, lp, grad, eps, w_key)
                    if adapt:
                        m_idx = step_idx_raw.astype(work_dtype)
                        eta = jnp.asarray(1.0, dtype=work_dtype) / (m_idx + t0)
                        h_bar_n = (
                            jnp.asarray(1.0, dtype=work_dtype) - eta
                        ) * h_bar + eta * (target_t - acc_p)
                        log_eps_n = jnp.clip(
                            mu - (jnp.sqrt(m_idx) / gamma) * h_bar_n,
                            log_eps_min,
                            log_eps_max,
                        )
                        weight = m_idx ** (-kappa)
                        log_eps_bar_n = (
                            weight * log_eps_n
                            + (jnp.asarray(1.0, dtype=work_dtype) - weight)
                            * log_eps_bar
                        )
                    else:
                        log_eps_n, log_eps_bar_n, h_bar_n = (
                            log_eps,
                            log_eps_bar,
                            h_bar,
                        )
                    return (q_n, lp_n, g_n, log_eps_n, log_eps_bar_n, h_bar_n), None

                init_warm = (q0, lp0, grad0, init_log_eps, init_log_eps, zero)
                (q_s, lp_s, g_s, _, final_log_eps_bar, _), _ = jax.lax.scan(
                    _warmup_body,
                    init_warm,
                    (jnp.arange(1, n_warmup + 1), warm_keys),
                )
                eps_final = (
                    jnp.exp(final_log_eps_bar) if adapt else jnp.exp(init_log_eps)
                )
            else:
                q_s, lp_s, g_s = q0, lp0, grad0
                eps_final = jnp.exp(init_log_eps)

            sample_keys = _split_key_grid(sample_key, n_samples, thin, ctx=_MCMC_CTX)

            def _sample_outer(
                carry: tuple[Any, Any, Any], thin_keys: Any
            ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any, Any, Any]]:
                def _thin_inner(
                    c_in: tuple[Any, Any, Any], t_key: PRNGKey
                ) -> tuple[tuple[Any, Any, Any], tuple[Any, Any]]:
                    qi, lpi, gi = c_in
                    qn, lpn, gn, _, acc_b, div_b = _hmc_step(
                        qi, lpi, gi, eps_final, t_key
                    )
                    return (qn, lpn, gn), (acc_b, div_b)

                (q_out, lp_out, g_out), (accs, divs) = jax.lax.scan(
                    _thin_inner, carry, thin_keys
                )
                return (q_out, lp_out, g_out), (
                    q_out,
                    lp_out,
                    jnp.sum(accs.astype(jnp.int32)),
                    jnp.sum(divs.astype(jnp.int32)),
                )

            _, (samples_chain, lps_chain, acc_counts, div_counts) = jax.lax.scan(
                _sample_outer, (q_s, lp_s, g_s), sample_keys
            )
            return (
                samples_chain,
                lps_chain,
                jnp.sum(acc_counts),
                jnp.sum(div_counts),
                eps_final,
            )

        def _run_all(init_flats: Any, chain_keys: Any, context: Any) -> Any:
            return jax.vmap(lambda q, k: _run_chain(q, k, context))(
                init_flats, chain_keys
            )

        compiled = jax.jit(_run_all) if self.jit else _run_all
        self._compiled_kernels[cache_key] = compiled
        return compiled

    def sample(
        self,
        init_params: PyTree,
        *,
        rng_key: PRNGKey,
        n_samples: int = 200,
        n_warmup: int = 100,
        n_chains: int = 2,
        thin: int = 1,
        init_jitter: float = 0.05,
        context: Any | None = None,
    ) -> MCMCResult:
        """Run multi-chain HMC from ``init_params`` and compute diagnostics."""

        samples_n = _validate_positive_int(n_samples, name="n_samples")
        warmup_n = _validate_nonnegative_int(n_warmup, name="n_warmup")
        chains_n = _validate_positive_int(n_chains, name="n_chains")
        thin_n = _validate_positive_int(thin, name="thin")
        jitter_scale = _validate_finite_float(
            init_jitter, name="init_jitter", nonnegative=True
        )
        if self.has_context and context is None:
            raise ValueError(
                "HMCSampler(..., has_context=True) requires context in sample()."
            )
        if not self.has_context and context is not None:
            raise ValueError(
                "HMCSampler(..., has_context=False) does not accept context."
            )

        jax, jnp = get_jax(_MCMC_CTX), get_jnp(_MCMC_CTX)
        flat_init, unravel = _ravel_real_pytree(init_params, ctx=_MCMC_CTX)
        dim = int(flat_init.shape[0])
        work_dtype = flat_init.dtype

        param_treedef = jax.tree_util.tree_structure(init_params)
        ctx_treedef = (
            jax.tree_util.tree_structure(context) if self.has_context else None
        )
        cache_key = (
            param_treedef,
            ctx_treedef,
            flat_init.shape,
            str(work_dtype),
            warmup_n,
            samples_n,
            chains_n,
            thin_n,
        )
        runner = self._get_or_compile_runner(
            unravel=unravel,
            cache_key=cache_key,
            dim=dim,
            work_dtype=work_dtype,
            n_warmup=warmup_n,
            n_samples=samples_n,
            n_chains=chains_n,
            thin=thin_n,
        )

        key_init, key_chains = jax.random.split(rng_key, 2)
        chain_keys = jax.random.split(key_chains, chains_n)
        if jitter_scale > 0.0:
            jitter = jnp.asarray(jitter_scale, dtype=work_dtype) * jax.random.normal(
                key_init, (chains_n, dim), dtype=work_dtype
            )
            init_flats = flat_init[None, :] + jitter
        else:
            init_flats = jnp.broadcast_to(flat_init[None, :], (chains_n, dim))

        samples_flat, log_probs, acc_counts, div_counts, eps_chains = runner(
            init_flats, chain_keys, context
        )
        samples_tree = jax.vmap(jax.vmap(unravel))(samples_flat)

        total_proposals = chains_n * samples_n * thin_n
        accept_rate = float(jnp.sum(acc_counts)) / float(total_proposals)
        n_divergences = int(jnp.sum(div_counts))
        adapted_step = float(jnp.mean(eps_chains))

        rhat_tree = (
            split_rhat(samples_tree) if chains_n >= 2 and samples_n >= 4 else None
        )
        ess_tree = effective_sample_size(samples_tree) if samples_n >= 4 else None

        warnings_list: list[str] = []
        if n_divergences > 0:
            warnings_list.append(
                f"Encountered {n_divergences} divergent transition(s); "
                "consider smaller step_size or reparameterization."
            )
        if accept_rate < 0.2:
            warnings_list.append(
                f"Low HMC acceptance rate ({accept_rate:.3f} < 0.200); "
                "posterior exploration may be poor."
            )
        max_rhat = _max_finite_tree_value(rhat_tree)
        if max_rhat is not None and max_rhat > 1.1:
            warnings_list.append(
                f"Split-Rhat reached {max_rhat:.3f} > 1.10; "
                "chains may not have converged."
            )

        return MCMCResult(
            samples=samples_tree,
            log_probs=log_probs,
            accept_rate=accept_rate,
            step_size=adapted_step,
            n_divergences=n_divergences,
            rhat=rhat_tree,
            ess=ess_tree,
            warnings=tuple(warnings_list),
            diagnostics={
                "dim": dim,
                "n_chains": chains_n,
                "n_samples": samples_n,
                "n_warmup": warmup_n,
                "thin": thin_n,
                "n_leapfrog": self.n_leapfrog,
                "chain_step_sizes": [float(v) for v in eps_chains],
                "dtype": str(work_dtype),
            },
            metadata=current_provenance(
                config={
                    "method": "hmc",
                    "n_chains": chains_n,
                    "n_samples": samples_n,
                    "n_warmup": warmup_n,
                    "thin": thin_n,
                    "n_leapfrog": self.n_leapfrog,
                    "adapt_step_size": self.adapt_step_size,
                    "jit": self.jit,
                }
            ),
        )


def sample_hmc(
    log_prob_fn: Callable[[PyTree], Any],
    init_params: PyTree,
    *,
    rng_key: PRNGKey,
    n_samples: int = 200,
    n_warmup: int = 100,
    n_chains: int = 2,
    step_size: float = 0.1,
    n_leapfrog: int = 5,
    thin: int = 1,
    target_accept: float = 0.75,
    adapt_step_size: bool = True,
    init_jitter: float = 0.05,
    jit: bool = True,
) -> MCMCResult:
    """Convenience one-shot wrapper around :class:`HMCSampler`."""

    sampler = HMCSampler(
        log_prob_fn,
        step_size=step_size,
        n_leapfrog=n_leapfrog,
        target_accept=target_accept,
        adapt_step_size=adapt_step_size,
        jit=jit,
        has_context=False,
    )
    return sampler.sample(
        init_params,
        rng_key=rng_key,
        n_samples=n_samples,
        n_warmup=n_warmup,
        n_chains=n_chains,
        thin=thin,
        init_jitter=init_jitter,
    )
