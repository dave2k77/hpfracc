"""Sample-based posterior predictive checks and simulation-based calibration."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite
from typing import Any

from hpfracc._backend import get_jax, get_jnp, validate_real_numeric_dtype
from hpfracc.config import Provenance, current_provenance
from hpfracc.prob._pytree import (
    _export_pytree,
    _ravel_real_pytree,
    _split_key_grid,
    _validate_finite_float,
    _validate_positive_int,
)
from hpfracc.prob.calibration import PosteriorPredictiveResult, weighted_quantile
from hpfracc.typing import PRNGKey, PyTree

_VAL_CTX = "hpfracc.prob posterior validation"


@dataclass(frozen=True, slots=True)
class PPCResult:
    """Summary metrics from :func:`posterior_predictive_check`."""

    empirical_coverage: float
    nominal_coverage: float | None
    rmse: float
    mean_abs_error: float
    mean_interval_width: float
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of PPC metrics and provenance."""

        return {
            "empirical_coverage": _export_pytree(self.empirical_coverage),
            "nominal_coverage": _export_pytree(self.nominal_coverage),
            "rmse": _export_pytree(self.rmse),
            "mean_abs_error": _export_pytree(self.mean_abs_error),
            "mean_interval_width": _export_pytree(self.mean_interval_width),
            "metadata": self.metadata.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SBCResult:
    """Summary rank diagnostics from :func:`simulation_based_calibration`."""

    ranks: Any
    n_replications: int
    n_posterior_draws: int
    n_bins: int
    chi2_stat: Any
    chi2_pvalue: Any
    max_ecdf_diff: Any
    rank_mean_z: Any
    warnings: tuple[str, ...] = ()
    diagnostics: dict[str, Any] = field(default_factory=dict)
    metadata: Provenance = field(default_factory=Provenance)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible export of SBC ranks, statistics, and metadata."""

        return {
            "ranks": _export_pytree(self.ranks),
            "n_replications": int(self.n_replications),
            "n_posterior_draws": int(self.n_posterior_draws),
            "n_bins": int(self.n_bins),
            "chi2_stat": _export_pytree(self.chi2_stat),
            "chi2_pvalue": _export_pytree(self.chi2_pvalue),
            "max_ecdf_diff": _export_pytree(self.max_ecdf_diff),
            "rank_mean_z": _export_pytree(self.rank_mean_z),
            "warnings": list(self.warnings),
            "diagnostics": _export_pytree(self.diagnostics),
            "metadata": self.metadata.to_dict(),
        }


def posterior_predictive_samples(
    model: Callable[..., Any],
    *,
    ts: PyTree,
    initial_state: PyTree,
    param_samples: PyTree,
    interval_mass: float = 0.9,
    observation_noise_scale: float | None = None,
    rng_key: PRNGKey | None = None,
    stochastic: bool = False,
    inputs: PyTree | None = None,
) -> PosteriorPredictiveResult:
    """Evaluate posterior predictive trajectories across parameter sample draws."""

    if not callable(model):
        raise TypeError(f"Expected callable model, got {type(model).__name__}.")
    if not isinstance(stochastic, bool):
        raise TypeError(f"Expected boolean stochastic flag, got {stochastic!r}.")
    mass = _validate_finite_float(interval_mass, name="interval_mass", unit_open=True)
    noise_sigma = (
        _validate_finite_float(
            observation_noise_scale, name="observation_noise_scale", positive=True
        )
        if observation_noise_scale is not None
        else None
    )
    if (stochastic or noise_sigma is not None) and rng_key is None:
        msg = (
            "rng_key is required when stochastic=True or "
            "observation_noise_scale is set."
        )
        raise ValueError(msg)

    jax, jnp = get_jax(_VAL_CTX), get_jnp(_VAL_CTX)
    leaves, _ = jax.tree_util.tree_flatten(param_samples)
    if not leaves:
        raise ValueError("Expected non-empty param_samples pytree.")
    leaf_arrays = [jnp.asarray(leaf) for leaf in leaves]
    for arr in leaf_arrays:
        validate_real_numeric_dtype(
            arr.dtype, message="Expected real numeric param_samples leaves."
        )
        if arr.ndim < 1 or arr.shape[0] < 1:
            msg = (
                "Expected each param_samples leaf to have a non-empty "
                "leading sample axis."
            )
            raise ValueError(msg)
    n_draws = int(leaf_arrays[0].shape[0])
    for arr in leaf_arrays[1:]:
        if int(arr.shape[0]) != n_draws:
            msg = (
                "Expected all param_samples leaves to share leading axis length "
                f"{n_draws}; got {arr.shape[0]}."
            )
            raise ValueError(msg)

    def _run_det(param_draw: PyTree) -> Any:
        result = model(
            ts=ts,
            initial_state=initial_state,
            params=param_draw,
            inputs=inputs,
        )
        return result.observed if result.observed is not None else result.latent_state

    def _run_stoch(param_draw: PyTree, draw_key: PRNGKey) -> Any:
        result = model(
            ts=ts,
            initial_state=initial_state,
            params=param_draw,
            rng_key=draw_key,
            inputs=inputs,
        )
        return result.observed if result.observed is not None else result.latent_state

    if stochastic:
        model_key, noise_key = jax.random.split(rng_key, 2)
        draw_keys = jax.random.split(model_key, n_draws)
        trajectories = jax.vmap(_run_stoch)(param_samples, draw_keys)
    else:
        noise_key = rng_key
        trajectories = jax.vmap(_run_det)(param_samples)

    traj_arr = jnp.asarray(trajectories)
    work_dtype = jnp.result_type(traj_arr.real.dtype, float)
    if noise_sigma is not None:
        noise = jnp.asarray(noise_sigma, dtype=work_dtype) * jax.random.normal(
            noise_key, traj_arr.shape, dtype=work_dtype
        )
        traj_arr = traj_arr + noise.astype(traj_arr.dtype)

    weights = jnp.full((n_draws,), 1.0 / n_draws, dtype=work_dtype)
    mean = jnp.mean(traj_arr, axis=0)
    alpha = (1.0 - mass) / 2.0
    lower = weighted_quantile(traj_arr, weights, alpha)
    upper = weighted_quantile(traj_arr, weights, 1.0 - alpha)
    return PosteriorPredictiveResult(
        trajectories=traj_arr,
        mean=mean,
        lower=lower,
        upper=upper,
        weights=weights,
        metadata=current_provenance(
            config={
                "method": "posterior_predictive_samples",
                "n_draws": n_draws,
                "interval_mass": mass,
                "stochastic": stochastic,
                "observation_noise_scale": noise_sigma,
            }
        ),
    )


def posterior_predictive_check(
    predictive: PosteriorPredictiveResult,
    observations: PyTree,
    *,
    nominal_coverage: float | None = None,
) -> PPCResult:
    """Compute empirical interval coverage, RMSE, MAE, and mean interval width."""

    if not isinstance(predictive, PosteriorPredictiveResult):
        raise TypeError(
            f"Expected PosteriorPredictiveResult, got {type(predictive).__name__}."
        )
    nom_cov = (
        _validate_finite_float(
            nominal_coverage, name="nominal_coverage", unit_open=True
        )
        if nominal_coverage is not None
        else None
    )

    jnp = get_jnp(_VAL_CTX)
    mean_arr = jnp.asarray(predictive.mean)
    lower_arr = jnp.asarray(predictive.lower)
    upper_arr = jnp.asarray(predictive.upper)
    obs_arr = jnp.asarray(observations)
    if obs_arr.shape != mean_arr.shape:
        msg = (
            "Expected observations shape to match predictive.mean shape "
            f"{mean_arr.shape}; got {obs_arr.shape}."
        )
        raise ValueError(msg)

    work_dtype = jnp.result_type(mean_arr.real.dtype, obs_arr.real.dtype, float)
    diff = mean_arr - obs_arr
    covered = (obs_arr >= lower_arr) & (obs_arr <= upper_arr)
    empirical_coverage = float(jnp.mean(covered.astype(work_dtype)))
    rmse = float(jnp.sqrt(jnp.mean(jnp.abs(diff) ** 2)))
    mae = float(jnp.mean(jnp.abs(diff)))
    mean_width = float(jnp.mean(upper_arr - lower_arr))

    return PPCResult(
        empirical_coverage=empirical_coverage,
        nominal_coverage=nom_cov,
        rmse=rmse,
        mean_abs_error=mae,
        mean_interval_width=mean_width,
        metadata=current_provenance(
            config={
                "method": "posterior_predictive_check",
                "nominal_coverage": nom_cov,
            }
        ),
    )


def _flatten_draws_matching_theta(
    draws: PyTree,
    *,
    theta_treedef: Any,
    theta_shapes: tuple[tuple[int, ...], ...],
    dim: int,
) -> Any:
    jax, jnp = get_jax(_VAL_CTX), get_jnp(_VAL_CTX)
    draw_leaves, draw_treedef = jax.tree_util.tree_flatten(draws)
    if draw_treedef != theta_treedef:
        msg = (
            "Expected infer_fn posterior draws to share pytree structure with "
            "prior_sample_fn parameters."
        )
        raise ValueError(msg)

    arrays = [jnp.asarray(leaf) for leaf in draw_leaves]
    for arr, expected_shape in zip(arrays, theta_shapes, strict=True):
        if arr.ndim != len(expected_shape) + 1 or arr.shape[1:] != expected_shape:
            msg = (
                "Expected each posterior draw leaf to have shape "
                f"(n_posterior_draws, *{expected_shape}); got {arr.shape}."
            )
            raise ValueError(msg)
    n_draws = int(arrays[0].shape[0])
    if n_draws < 1:
        raise ValueError("Expected at least 1 posterior draw per SBC replication.")
    for arr in arrays[1:]:
        if int(arr.shape[0]) != n_draws:
            msg = (
                "Expected consistent n_posterior_draws across leaves; "
                f"got {arr.shape[0]} vs {n_draws}."
            )
            raise ValueError(msg)

    flat_cols = [arr.reshape((n_draws, -1)) for arr in arrays]
    flat_matrix = jnp.concatenate(flat_cols, axis=1)
    if int(flat_matrix.shape[1]) != dim:
        raise ValueError(
            f"Expected flattened posterior dimension {dim}, got {flat_matrix.shape[1]}."
        )
    return flat_matrix


def simulation_based_calibration(
    prior_sample_fn: Callable[[PRNGKey], PyTree],
    simulate_fn: Callable[[PyTree, PRNGKey], PyTree],
    infer_fn: Callable[[PyTree, PRNGKey], PyTree],
    *,
    rng_key: PRNGKey,
    n_replications: int = 64,
    n_bins: int = 10,
) -> SBCResult:
    """Run Talts et al. Simulation-Based Calibration across prior simulations."""

    if not (callable(prior_sample_fn) and callable(simulate_fn) and callable(infer_fn)):
        raise TypeError("Expected callable prior_sample_fn, simulate_fn, and infer_fn.")
    reps = _validate_positive_int(n_replications, name="n_replications")
    if reps < 2:
        raise ValueError(f"Expected n_replications >= 2, got {n_replications!r}.")
    requested_bins = _validate_positive_int(n_bins, name="n_bins")
    if requested_bins < 2:
        raise ValueError(f"Expected n_bins >= 2, got {n_bins!r}.")

    import numpy as np

    jax, jnp = get_jax(_VAL_CTX), get_jnp(_VAL_CTX)
    from jax.scipy.special import gammaincc

    rep_keys = _split_key_grid(rng_key, reps, 3, ctx=_VAL_CTX)

    ranks_rows: list[np.ndarray] = []
    dim: int | None = None
    n_draws: int | None = None
    theta_treedef: Any = None
    theta_shapes: tuple[tuple[int, ...], ...] = ()

    for idx in range(reps):
        prior_key, sim_key, infer_key = rep_keys[idx]
        theta = prior_sample_fn(prior_key)
        flat_theta, _ = _ravel_real_pytree(theta, ctx=_VAL_CTX)
        cur_treedef = jax.tree_util.tree_structure(theta)
        cur_shapes = tuple(
            jnp.asarray(leaf).shape for leaf in jax.tree_util.tree_leaves(theta)
        )
        cur_dim = int(flat_theta.shape[0])

        if dim is None:
            dim = cur_dim
            theta_treedef = cur_treedef
            theta_shapes = cur_shapes
        elif (
            cur_treedef != theta_treedef or cur_dim != dim or cur_shapes != theta_shapes
        ):
            msg = (
                "prior_sample_fn produced inconsistent pytree shapes "
                "across replications."
            )
            raise ValueError(msg)

        observed = simulate_fn(theta, sim_key)
        draws = infer_fn(observed, infer_key)
        flat_draws = _flatten_draws_matching_theta(
            draws, theta_treedef=theta_treedef, theta_shapes=cur_shapes, dim=dim
        )
        if n_draws is None:
            n_draws = int(flat_draws.shape[0])
        elif int(flat_draws.shape[0]) != n_draws:
            msg = (
                "infer_fn produced inconsistent n_posterior_draws across replications; "
                f"got {flat_draws.shape[0]} vs {n_draws}."
            )
            raise ValueError(msg)

        rank_vec = np.asarray(
            jnp.sum(flat_draws < flat_theta[None, :], axis=0), dtype=np.int64
        )
        ranks_rows.append(rank_vec)

    assert dim is not None and n_draws is not None
    ranks_np = np.stack(ranks_rows, axis=0)
    eff_bins = min(requested_bins, n_draws + 1)

    possible_ranks = np.arange(n_draws + 1, dtype=np.int64)
    rank_to_bin = (possible_ranks * eff_bins) // (n_draws + 1)
    bin_rank_counts = np.bincount(rank_to_bin, minlength=eff_bins).astype(np.float64)
    expected = reps * bin_rank_counts / float(n_draws + 1)

    chi2_stats = np.empty(dim, dtype=np.float64)
    pvalues = np.empty(dim, dtype=np.float64)
    max_ecdf_diffs = np.empty(dim, dtype=np.float64)
    rank_mean_zs = np.empty(dim, dtype=np.float64)

    unif_cdf = (np.arange(n_draws + 1, dtype=np.float64) + 1.0) / float(n_draws + 1)
    rank_se = (float(n_draws) * float(n_draws + 2) / (12.0 * float(reps))) ** 0.5
    dof_half = 0.5 * float(eff_bins - 1)

    for col in range(dim):
        col_ranks = ranks_np[:, col]
        col_bins = (col_ranks * eff_bins) // (n_draws + 1)
        obs_counts = np.bincount(col_bins, minlength=eff_bins).astype(np.float64)
        stat = float(np.sum(((obs_counts - expected) ** 2) / expected))
        chi2_stats[col] = stat
        pvalues[col] = float(gammaincc(dof_half, 0.5 * stat))

        emp_counts = np.bincount(col_ranks, minlength=n_draws + 1).astype(np.float64)
        emp_cdf = np.cumsum(emp_counts) / float(reps)
        max_ecdf_diffs[col] = float(np.max(np.abs(emp_cdf - unif_cdf)))
        rank_mean_zs[col] = (float(np.mean(col_ranks)) - 0.5 * float(n_draws)) / rank_se

    warnings_list: list[str] = []
    min_pval = float(np.min(pvalues))
    if not isfinite(min_pval) or min_pval < 0.01:
        warnings_list.append(
            f"SBC rank uniformity test flagged potential miscalibration "
            f"(min chi2 p-value = {min_pval:.4g} < 0.01)."
        )

    return SBCResult(
        ranks=jnp.asarray(ranks_np, dtype=jnp.int32),
        n_replications=reps,
        n_posterior_draws=n_draws,
        n_bins=eff_bins,
        chi2_stat=jnp.asarray(chi2_stats),
        chi2_pvalue=jnp.asarray(pvalues),
        max_ecdf_diff=jnp.asarray(max_ecdf_diffs),
        rank_mean_z=jnp.asarray(rank_mean_zs),
        warnings=tuple(warnings_list),
        diagnostics={
            "dim": dim,
            "requested_bins": requested_bins,
            "effective_bins": eff_bins,
            "min_chi2_pvalue": min_pval,
            "max_abs_rank_mean_z": float(np.max(np.abs(rank_mean_zs))),
            "max_ecdf_diff_overall": float(np.max(max_ecdf_diffs)),
        },
        metadata=current_provenance(
            config={
                "method": "simulation_based_calibration",
                "n_replications": reps,
                "n_posterior_draws": n_draws,
                "n_bins": eff_bins,
            }
        ),
    )
