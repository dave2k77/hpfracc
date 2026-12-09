"""Experiment configuration, manifest verification, and reproducible runners."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any

from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.config.base import (
    ExperimentMetadata,
    Provenance,
    RuntimeTarget,
    current_provenance,
)

SUPPORTED_WORKFLOWS: tuple[str, ...] = (
    "fode_recovery",
    "probabilistic_vi_hmc",
    "phantom_criticality",
)


def _json_safe(value: Any, *, field_name: str) -> Any:
    """Convert nested mappings/sequences into JSON-safe Python primitives."""

    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        try:
            json.dumps(value, allow_nan=False)
        except ValueError as exc:
            raise ValueError(
                f"Expected finite numeric value in {field_name}, got {value!r}."
            ) from exc
        return value
    if isinstance(value, Mapping):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise ValueError(
                    f"Expected string keys in {field_name}, got {type(k).__name__}."
                )
            cleaned[k] = _json_safe(v, field_name=f"{field_name}.{k}")
        return cleaned
    if isinstance(value, (list, tuple)):
        return [
            _json_safe(item, field_name=f"{field_name}[{idx}]")
            for idx, item in enumerate(value)
        ]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_safe(tolist(), field_name=field_name)
    raise ValueError(
        f"Unsupported non-JSON value of type {type(value).__name__} in {field_name}."
    )


def _validate_mapping(value: Any, *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"Expected mapping for {field_name}, got {type(value).__name__}."
        )
    cleaned = _json_safe(value, field_name=field_name)
    assert isinstance(cleaned, dict)
    json.dumps(cleaned, sort_keys=True, allow_nan=False)
    return cleaned


def _validate_nonempty_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for {field_name}, got {value!r}.")
    return value


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Typed, hashable experiment specification for reproducible workflows."""

    name: str
    workflow: str
    seed: int = 0
    parameters: dict[str, Any] = field(default_factory=dict)
    solver_config: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.name, field_name="name")
        _validate_nonempty_str(self.workflow, field_name="workflow")
        if isinstance(self.seed, bool) or not isinstance(self.seed, Integral):
            raise ValueError(f"Expected integer seed, got {self.seed!r}.")
        object.__setattr__(self, "seed", int(self.seed))
        object.__setattr__(
            self,
            "parameters",
            _validate_mapping(self.parameters, field_name="parameters"),
        )
        object.__setattr__(
            self,
            "solver_config",
            _validate_mapping(self.solver_config, field_name="solver_config"),
        )
        if not isinstance(self.description, str):
            raise ValueError(
                f"Expected string description, got {type(self.description).__name__}."
            )
        if isinstance(self.tags, (str, bytes)) or not isinstance(self.tags, Sequence):
            raise ValueError("Expected sequence of string tags.")
        cleaned_tags: list[str] = []
        for idx, tag in enumerate(self.tags):
            if not isinstance(tag, str):
                raise ValueError(f"Expected string at tags[{idx}], got {tag!r}.")
            cleaned_tags.append(tag)
        object.__setattr__(self, "tags", tuple(cleaned_tags))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation of the experiment configuration."""

        return {
            "name": self.name,
            "workflow": self.workflow,
            "seed": self.seed,
            "parameters": _validate_mapping(self.parameters, field_name="parameters"),
            "solver_config": _validate_mapping(
                self.solver_config, field_name="solver_config"
            ),
            "description": self.description,
            "tags": list(self.tags),
        }

    def canonical_json(self) -> str:
        """Return deterministic compact JSON for content hashing."""

        return json.dumps(
            self.to_dict(),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )

    def config_sha256(self) -> str:
        """Return the SHA-256 hex digest of :meth:`canonical_json`."""

        return _sha256_bytes(self.canonical_json().encode("utf-8"))

    def to_metadata(self, provenance: Provenance | None = None) -> ExperimentMetadata:
        """Convert this config into :class:`ExperimentMetadata`."""

        return ExperimentMetadata(
            name=self.name,
            description=self.description,
            tags=self.tags,
            provenance=provenance if provenance is not None else Provenance(),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ExperimentConfig:
        """Construct and validate an :class:`ExperimentConfig` from a mapping."""

        if not isinstance(payload, Mapping):
            raise ValueError(
                "Expected mapping payload for ExperimentConfig, got "
                f"{type(payload).__name__}."
            )
        if "name" not in payload or "workflow" not in payload:
            raise ValueError("ExperimentConfig requires 'name' and 'workflow' fields.")
        raw_tags = payload.get("tags", ())
        if isinstance(raw_tags, (str, bytes)) or not isinstance(raw_tags, Sequence):
            raise ValueError("Expected sequence for 'tags'.")
        return cls(
            name=payload["name"],
            workflow=payload["workflow"],
            seed=payload.get("seed", 0),
            parameters=payload.get("parameters", {}),
            solver_config=payload.get("solver_config", {}),
            description=payload.get("description", ""),
            tags=tuple(raw_tags),
        )

    def save(self, path: str | Path) -> Path:
        """Write configuration JSON to disk without pickle."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)
        target.write_text(text + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ExperimentConfig:
        """Load and validate an :class:`ExperimentConfig` JSON file."""

        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def _provenance_from_dict(payload: Mapping[str, Any]) -> Provenance:
    if not isinstance(payload, Mapping):
        raise ValueError(
            f"Expected mapping for provenance, got {type(payload).__name__}."
        )
    target_val = payload.get("runtime_target")
    runtime_target = RuntimeTarget(target_val) if target_val is not None else None
    return Provenance(
        package_version=str(payload["package_version"]),
        commit_hash=payload.get("commit_hash"),
        backend=str(payload["backend"]),
        runtime_target=runtime_target,
        timestamp_utc=str(payload["timestamp_utc"]),
        config=_validate_mapping(
            payload.get("config", {}), field_name="provenance.config"
        ),
    )


@dataclass(frozen=True, slots=True)
class ExperimentManifest:
    """Reproducibility manifest linking config hash, provenance, and artifacts."""

    config: ExperimentConfig
    provenance: Provenance
    config_sha256: str
    status: str = "completed"
    summary: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    artifact_sha256: dict[str, str] = field(default_factory=dict)
    disclaimer: str = NON_CLINICAL_DISCLAIMER

    def __post_init__(self) -> None:
        if not isinstance(self.config, ExperimentConfig):
            raise TypeError(
                f"Expected ExperimentConfig, got {type(self.config).__name__}."
            )
        if not isinstance(self.provenance, Provenance):
            raise TypeError(
                f"Expected Provenance, got {type(self.provenance).__name__}."
            )
        _validate_nonempty_str(self.config_sha256, field_name="config_sha256")
        _validate_nonempty_str(self.status, field_name="status")
        _validate_nonempty_str(self.disclaimer, field_name="disclaimer")
        object.__setattr__(
            self,
            "summary",
            _validate_mapping(self.summary, field_name="summary"),
        )
        if not isinstance(self.artifacts, Mapping):
            raise ValueError("Expected mapping for artifacts.")
        object.__setattr__(
            self,
            "artifacts",
            {
                _validate_nonempty_str(
                    k, field_name="artifacts.key"
                ): _validate_nonempty_str(v, field_name=f"artifacts[{k!r}]")
                for k, v in self.artifacts.items()
            },
        )
        if not isinstance(self.artifact_sha256, Mapping):
            raise ValueError("Expected mapping for artifact_sha256.")
        object.__setattr__(
            self,
            "artifact_sha256",
            {
                _validate_nonempty_str(
                    k, field_name="artifact_sha256.key"
                ): _validate_nonempty_str(v, field_name=f"artifact_sha256[{k!r}]")
                for k, v in self.artifact_sha256.items()
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation of the experiment manifest."""

        payload = {
            "config": self.config.to_dict(),
            "provenance": _json_safe(
                self.provenance.to_dict(), field_name="provenance"
            ),
            "config_sha256": self.config_sha256,
            "status": self.status,
            "summary": _validate_mapping(self.summary, field_name="summary"),
            "artifacts": dict(self.artifacts),
            "artifact_sha256": dict(self.artifact_sha256),
            "disclaimer": self.disclaimer,
        }
        json.dumps(payload, allow_nan=False)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ExperimentManifest:
        """Reconstruct an :class:`ExperimentManifest` from a decoded JSON mapping."""

        if not isinstance(payload, Mapping):
            raise ValueError(
                "Expected mapping for ExperimentManifest, got "
                f"{type(payload).__name__}."
            )
        for req in ("config", "provenance", "config_sha256"):
            if req not in payload:
                raise ValueError(f"ExperimentManifest requires {req!r}.")
        return cls(
            config=ExperimentConfig.from_dict(payload["config"]),
            provenance=_provenance_from_dict(payload["provenance"]),
            config_sha256=payload["config_sha256"],
            status=payload.get("status", "completed"),
            summary=payload.get("summary", {}),
            artifacts=payload.get("artifacts", {}),
            artifact_sha256=payload.get("artifact_sha256", {}),
            disclaimer=payload.get("disclaimer", NON_CLINICAL_DISCLAIMER),
        )

    def save(self, path: str | Path) -> Path:
        """Save the manifest JSON to ``path`` without pickle."""

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)
        target.write_text(text + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> ExperimentManifest:
        """Load and validate an :class:`ExperimentManifest` JSON file."""

        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        return cls.from_dict(payload)


def verify_manifest(
    manifest: ExperimentManifest | str | Path,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Verify config hash, provenance metadata, disclaimer, and artifact integrity."""

    if isinstance(manifest, (str, Path)):
        manifest_path = Path(manifest)
        manifest_obj = ExperimentManifest.load(manifest_path)
        resolved_base = Path(base_dir) if base_dir is not None else manifest_path.parent
    elif isinstance(manifest, ExperimentManifest):
        manifest_obj = manifest
        resolved_base = Path(base_dir) if base_dir is not None else Path.cwd()
    else:
        raise TypeError(
            f"Expected ExperimentManifest or path, got {type(manifest).__name__}."
        )

    config_hash_ok = manifest_obj.config_sha256 == manifest_obj.config.config_sha256()
    missing_artifacts: list[str] = []
    hash_mismatches: list[str] = []

    for key, rel_or_abs in sorted(manifest_obj.artifacts.items()):
        artifact_path = Path(rel_or_abs)
        if not artifact_path.is_absolute():
            artifact_path = resolved_base / artifact_path
        if not artifact_path.is_file():
            missing_artifacts.append(key)
            continue
        expected_hash = manifest_obj.artifact_sha256.get(key)
        if expected_hash is not None:
            actual_hash = _sha256_file(artifact_path)
            if actual_hash != expected_hash:
                hash_mismatches.append(key)

    artifacts_ok = not missing_artifacts and not hash_mismatches
    disclaimer_present = isinstance(manifest_obj.disclaimer, str) and bool(
        manifest_obj.disclaimer.strip()
    )
    prov = manifest_obj.provenance
    provenance_ok = bool(
        isinstance(prov.package_version, str)
        and prov.package_version.strip()
        and isinstance(prov.backend, str)
        and prov.backend.strip()
        and isinstance(prov.timestamp_utc, str)
        and prov.timestamp_utc.strip()
    )
    valid = config_hash_ok and artifacts_ok and disclaimer_present and provenance_ok
    return {
        "valid": valid,
        "config_hash_ok": config_hash_ok,
        "artifacts_ok": artifacts_ok,
        "missing_artifacts": missing_artifacts,
        "hash_mismatches": hash_mismatches,
        "disclaimer_present": disclaimer_present,
        "provenance_ok": provenance_ok,
    }


def _resolve_workflow_dtype(
    solver_config: Mapping[str, Any], *, jnp: Any
) -> tuple[Any, str]:
    dtype_name = str(solver_config.get("dtype", "float32"))
    if dtype_name == "float32":
        return jnp.float32, "float32"
    if dtype_name == "float64":
        return jnp.float64, "float64"
    raise ValueError(
        "Expected solver_config['dtype'] in ('float32', 'float64'), got "
        f"{dtype_name!r}."
    )


def _run_fode_recovery(
    config: ExperimentConfig, *, write_plots: bool
) -> tuple[dict[str, Any], dict[str, str], Any]:
    import jax.numpy as jnp

    import hpfracc as hp

    params_cfg = config.parameters
    solver_cfg = config.solver_config
    dtype, dtype_name = _resolve_workflow_dtype(solver_cfg, jnp=jnp)

    n_steps = int(params_cfg.get("n_steps", 41))
    t_end = float(params_cfg.get("t_end", 1.0))
    order_val = float(solver_cfg.get("order", 0.75))
    true_rate = float(params_cfg.get("true_rate", -0.8))
    init_rate = float(params_cfg.get("init_rate", -0.4))
    y0_val = float(params_cfg.get("y0", 1.0))
    train_steps = int(params_cfg.get("train_steps", 120))
    lr = float(params_cfg.get("lr", 0.05))

    ts = jnp.linspace(0.0, t_end, n_steps, dtype=dtype)
    dt = float(ts[1] - ts[0])
    solver = hp.solvers.PredictorCorrector(
        dt=dt, order=jnp.asarray(order_val, dtype=dtype)
    )

    def linear_dynamics(
        t: Any,
        state: Any,
        params: Mapping[str, Any],
        *,
        rng_key: Any = None,
        inputs: Any = None,
    ) -> Any:
        del t, rng_key, inputs
        return params["rate"] * state

    model = hp.nn.NeuralFODE(dynamics=linear_dynamics, solver=solver)
    y0 = jnp.array([y0_val], dtype=dtype)
    target = model(
        ts=ts,
        initial_state=y0,
        params={"rate": jnp.asarray(true_rate, dtype=dtype)},
    ).latent_state

    def loss_fn(params: Mapping[str, Any]) -> Any:
        pred = model(ts=ts, initial_state=y0, params=params).latent_state
        return hp.nn.mse_loss(pred, target)

    init_params = {"rate": jnp.asarray(init_rate, dtype=dtype)}
    trainer = hp.train.Trainer(loss_fn, hp.train.adam(lr))
    train_res = trainer.fit(init_params, n_steps=train_steps)
    fitted = model(ts=ts, initial_state=y0, params=train_res.best_params).latent_state
    est_rate = float(train_res.best_params["rate"])

    summary = {
        "workflow": config.workflow,
        "true_rate": true_rate,
        "estimated_rate": est_rate,
        "abs_error": abs(est_rate - true_rate),
        "initial_loss": float(train_res.loss_history[0]),
        "final_loss": float(train_res.best_loss),
        "n_train_steps": int(train_res.n_steps),
        "dtype": str(fitted.dtype),
        "requested_dtype": dtype_name,
    }
    svg_outputs: dict[str, str] = {}
    if write_plots:
        traj_plot = hp.viz.plot_trajectory(
            ts,
            [target[:, 0], fitted[:, 0]],
            labels=["target", "fitted"],
            title=f"{config.name} trajectory",
            ylabel="x(t)",
        )
        svg_outputs["trajectory_plot"] = traj_plot.svg
    return summary, svg_outputs, None


def _run_probabilistic_vi_hmc(
    config: ExperimentConfig, *, write_plots: bool
) -> tuple[dict[str, Any], dict[str, str], Any]:
    import jax
    import jax.numpy as jnp

    import hpfracc as hp

    params_cfg = config.parameters
    solver_cfg = config.solver_config
    dtype, dtype_name = _resolve_workflow_dtype(solver_cfg, jnp=jnp)

    n_steps = int(params_cfg.get("n_steps", 21))
    t_end = float(params_cfg.get("t_end", 1.0))
    order_val = float(solver_cfg.get("order", 0.75))
    true_rate = float(params_cfg.get("true_rate", -0.8))
    init_rate = float(params_cfg.get("init_rate", -0.5))
    y0_val = float(params_cfg.get("y0", 1.0))
    noise_scale = float(params_cfg.get("noise_scale", 0.03))
    prior_scale = float(params_cfg.get("prior_scale", 2.0))
    vi_steps = int(params_cfg.get("vi_steps", 350))
    vi_mc_samples = int(params_cfg.get("vi_mc_samples", 16))
    vi_posterior_samples = int(params_cfg.get("vi_posterior_samples", 256))
    vi_init_log_scale = float(params_cfg.get("vi_init_log_scale", -2.5))
    hmc_samples = int(params_cfg.get("hmc_samples", 200))
    hmc_warmup = int(params_cfg.get("hmc_warmup", 100))
    hmc_chains = int(params_cfg.get("hmc_chains", 2))
    step_size = float(params_cfg.get("step_size", 0.008))
    n_leapfrog = int(params_cfg.get("n_leapfrog", 3))
    interval_mass = float(params_cfg.get("interval_mass", 0.9))

    ts = jnp.linspace(0.0, t_end, n_steps, dtype=dtype)
    dt = float(ts[1] - ts[0])
    solver = hp.solvers.PredictorCorrector(
        dt=dt, order=jnp.asarray(order_val, dtype=dtype)
    )

    def linear_dynamics(
        t: Any,
        state: Any,
        params: Mapping[str, Any],
        *,
        rng_key: Any = None,
        inputs: Any = None,
    ) -> Any:
        del t, rng_key, inputs
        return params["rate"] * state

    model = hp.nn.NeuralFODE(dynamics=linear_dynamics, solver=solver)
    y0 = jnp.array([y0_val], dtype=dtype)
    clean = model(
        ts=ts,
        initial_state=y0,
        params={"rate": jnp.asarray(true_rate, dtype=dtype)},
    ).latent_state

    key_obs, key_vi, key_hmc, key_ppc = jax.random.split(
        jax.random.PRNGKey(config.seed), 4
    )
    obs = clean + jnp.asarray(noise_scale, dtype=dtype) * jax.random.normal(
        key_obs, clean.shape, dtype=dtype
    )

    def log_post(params: Mapping[str, Any]) -> Any:
        prior = -0.5 * (params["rate"] / prior_scale) ** 2
        pred = model(ts=ts, initial_state=y0, params=params).latent_state
        return prior + hp.prob.gaussian_log_likelihood(
            pred, obs, noise_scale=noise_scale
        )

    init_params = {"rate": jnp.asarray(init_rate, dtype=dtype)}
    vi_res = hp.prob.fit_vi(
        log_post,
        init_params,
        rng_key=key_vi,
        n_steps=vi_steps,
        n_mc_samples=vi_mc_samples,
        n_posterior_samples=vi_posterior_samples,
        init_log_scale=vi_init_log_scale,
    )
    hmc_res = hp.prob.sample_hmc(
        log_post,
        vi_res.loc,
        rng_key=key_hmc,
        n_samples=hmc_samples,
        n_warmup=hmc_warmup,
        n_chains=hmc_chains,
        step_size=step_size,
        n_leapfrog=n_leapfrog,
    )
    flat_samples = hp.prob.flatten_chains(hmc_res.samples)
    predictive = hp.prob.posterior_predictive_samples(
        model,
        ts=ts,
        initial_state=y0,
        param_samples=flat_samples,
        interval_mass=interval_mass,
        observation_noise_scale=noise_scale,
        rng_key=key_ppc,
    )
    ppc = hp.prob.posterior_predictive_check(
        predictive, obs, nominal_coverage=interval_mass
    )

    summary = {
        "workflow": config.workflow,
        "true_rate": true_rate,
        "vi_mean": float(vi_res.loc["rate"]),
        "vi_std": float(vi_res.scale["rate"]),
        "hmc_mean": float(jnp.mean(flat_samples["rate"])),
        "hmc_std": float(jnp.std(flat_samples["rate"])),
        "hmc_rhat": float(hmc_res.rhat["rate"]),
        "hmc_ess": float(hmc_res.ess["rate"]),
        "ppc_coverage": float(ppc.empirical_coverage),
        "ppc_rmse": float(ppc.rmse),
        "dtype": str(hmc_res.samples["rate"].dtype),
        "requested_dtype": dtype_name,
    }
    svg_outputs: dict[str, str] = {}
    if write_plots:
        post_plot = hp.viz.plot_posterior(
            flat_samples["rate"],
            reference_value=true_rate,
            credible_mass=interval_mass,
            title=f"{config.name} posterior",
            xlabel="rate",
        )
        traj_plot = hp.viz.plot_trajectory(
            ts,
            [obs[:, 0], predictive.mean[:, 0]],
            labels=["observed", "predictive_mean"],
            lower=predictive.lower[:, 0],
            upper=predictive.upper[:, 0],
            title=f"{config.name} posterior predictive",
            ylabel="x(t)",
        )
        svg_outputs["posterior_plot"] = post_plot.svg
        svg_outputs["trajectory_plot"] = traj_plot.svg
    return summary, svg_outputs, None


def _run_phantom_criticality(
    config: ExperimentConfig, *, write_plots: bool
) -> tuple[dict[str, Any], dict[str, str], Any]:
    import jax
    import jax.numpy as jnp

    import hpfracc as hp

    params_cfg = config.parameters
    solver_cfg = config.solver_config
    dtype, dtype_name = _resolve_workflow_dtype(solver_cfg, jnp=jnp)

    n_nodes = int(params_cfg.get("n_nodes", 12))
    n_modules = int(params_cfg.get("n_modules", 3))
    p_intra = float(params_cfg.get("p_intra", 0.65))
    p_inter = float(params_cfg.get("p_inter", 0.1))
    n_channels = int(params_cfg.get("n_channels", 6))
    n_steps = int(params_cfg.get("n_steps", 401))
    t_end = float(params_cfg.get("t_end", 20.0))
    order_val = float(solver_cfg.get("order", 0.8))
    trials_per_regime = int(params_cfg.get("trials_per_regime", 1))
    observation_noise_scale = float(params_cfg.get("observation_noise_scale", 0.02))
    stochastic = bool(params_cfg.get("stochastic", True))
    sigma = float(params_cfg.get("sigma", 0.03))
    min_avalanches = int(params_cfg.get("min_avalanches", 5))
    save_dataset = bool(params_cfg.get("save_dataset", False))

    key_conn, key_lead, key_data, key_report = jax.random.split(
        jax.random.PRNGKey(config.seed), 4
    )
    connectome = hp.brain.random_modular(
        n_nodes,
        n_modules=n_modules,
        p_intra=p_intra,
        p_inter=p_inter,
        rng_key=key_conn,
        target_spectral_radius=1.0,
        dtype=dtype,
    )
    node_model = hp.brain.FractionalWilsonCowan(connectivity=connectome)
    lead_field = hp.observe.LinearLeadField.synthetic(
        n_channels,
        n_nodes,
        rng_key=key_lead,
        zero_mean_reference=True,
        dtype=dtype,
    )

    def linear_noise_diffusion(
        t: Any,
        state: Any,
        params: Mapping[str, Any],
        *,
        rng_key: Any = None,
        inputs: Any = None,
    ) -> Any:
        del t, rng_key, inputs
        return jnp.full_like(state, params.get("sigma", sigma))

    phantom = hp.brain.PhantomBrain(
        connectome=connectome,
        node_model=node_model,
        observation=lead_field,
        diffusion=linear_noise_diffusion,
    )

    ts = jnp.linspace(0.0, t_end, n_steps, dtype=dtype)
    dt = float(ts[1] - ts[0])
    solver = hp.solvers.PredictorCorrector(
        dt=dt, order=jnp.asarray(order_val, dtype=dtype)
    )
    dataset = hp.data.generate_synthetic_eeg(
        phantom,
        ts=ts,
        solver=solver,
        regimes=hp.data.default_regime_specs(),
        trials_per_regime=trials_per_regime,
        rng_key=key_data,
        stochastic=stochastic,
        observation_noise_scale=observation_noise_scale,
    )

    regime_summaries: dict[str, dict[str, Any]] = {}
    regime_channel0_series: list[Any] = []
    regime_labels_ordered: list[str] = []
    seen_labels: dict[str, list[int]] = {}
    for idx, label in enumerate(dataset.regime_labels):
        seen_labels.setdefault(label, []).append(idx)

    for r_idx, (label, idxs) in enumerate(seen_labels.items()):
        trial_signals = dataset.signals[idxs[0]]
        rep = hp.metrics.criticality.report(
            trial_signals,
            dt=dt,
            metrics=("psd_slope", "dfa", "avalanche", "branching_ratio"),
            rng_key=jax.random.fold_in(key_report, r_idx),
            min_avalanches=min_avalanches,
        )
        traj_stats = hp.metrics.trajectory_summary(trial_signals, dt=dt)
        regime_summaries[label] = {
            "point_estimates": _json_safe(
                rep.point_estimates, field_name=f"{label}.point_estimates"
            ),
            "interval_estimates": _json_safe(
                {k: list(v) for k, v in rep.interval_estimates.items()},
                field_name=f"{label}.interval_estimates",
            ),
            "mean_latent_e": float(jnp.mean(dataset.latent_states[idxs[0], :, :, 0])),
            "eeg_rms": float(jnp.mean(traj_stats.rms)),
        }
        regime_labels_ordered.append(label)
        regime_channel0_series.append(trial_signals[:, 0])

    summary = {
        "workflow": config.workflow,
        "n_nodes": n_nodes,
        "n_channels": n_channels,
        "n_steps": n_steps,
        "dt": dt,
        "dtype": str(dataset.signals.dtype),
        "requested_dtype": dtype_name,
        "regimes": regime_summaries,
    }
    svg_outputs: dict[str, str] = {}
    if write_plots:
        conn_plot = hp.viz.plot_connectome(
            connectome,
            title=f"{config.name} connectome",
        )
        traj_plot = hp.viz.plot_trajectory(
            ts,
            regime_channel0_series,
            labels=regime_labels_ordered,
            title=f"{config.name} synthetic EEG ch0",
            ylabel="Signal (a.u.)",
        )
        spec_freqs = None
        spec_curves: list[Any] = []
        for label in regime_labels_ordered:
            idx0 = seen_labels[label][0]
            spec = hp.metrics.power_spectral_density(dataset.signals[idx0], dt=dt)
            if spec_freqs is None:
                spec_freqs = spec.frequencies
            spec_curves.append(jnp.mean(spec.psd, axis=1))
        spec_plot = hp.viz.plot_spectrum(
            spec_freqs,
            spec_curves,
            labels=regime_labels_ordered,
            title=f"{config.name} mean PSD",
        )
        svg_outputs["connectome_plot"] = conn_plot.svg
        svg_outputs["trajectory_plot"] = traj_plot.svg
        svg_outputs["spectrum_plot"] = spec_plot.svg

    return summary, svg_outputs, dataset if save_dataset else None


def run_experiment(
    config: ExperimentConfig,
    *,
    output_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    write_plots: bool = True,
) -> ExperimentManifest:
    """Execute a named workflow and return an :class:`ExperimentManifest`."""

    if not isinstance(config, ExperimentConfig):
        raise TypeError(f"Expected ExperimentConfig, got {type(config).__name__}.")
    if config.workflow not in SUPPORTED_WORKFLOWS:
        msg = (
            f"Unknown workflow {config.workflow!r}; expected one of "
            f"{SUPPORTED_WORKFLOWS}."
        )
        raise ValueError(msg)
    if not isinstance(write_plots, bool):
        raise TypeError(f"Expected boolean write_plots flag, got {write_plots!r}.")

    if config.workflow == "fode_recovery":
        summary, svg_outputs, dataset = _run_fode_recovery(
            config, write_plots=write_plots
        )
    elif config.workflow == "probabilistic_vi_hmc":
        summary, svg_outputs, dataset = _run_probabilistic_vi_hmc(
            config, write_plots=write_plots
        )
    else:
        summary, svg_outputs, dataset = _run_phantom_criticality(
            config, write_plots=write_plots
        )

    config_hash = config.config_sha256()
    provenance = current_provenance(
        config={
            "experiment_name": config.name,
            "workflow": config.workflow,
            "seed": config.seed,
            "config_sha256": config_hash,
        }
    )

    artifacts: dict[str, str] = {}
    artifact_sha256: dict[str, str] = {}

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        target_manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else out_path / "manifest.json"
        )
        manifest_dir = target_manifest.resolve().parent

        def _register_file(key: str, file_path: Path) -> None:
            rel = Path(
                os.path.relpath(file_path.resolve(), start=manifest_dir)
            ).as_posix()
            artifacts[key] = rel
            artifact_sha256[key] = _sha256_file(file_path)

        report_file = out_path / "report.json"
        report_payload = {
            "config_sha256": config_hash,
            "summary": summary,
            "provenance": provenance.to_dict(),
            "disclaimer": NON_CLINICAL_DISCLAIMER,
        }
        report_file.write_text(
            json.dumps(report_payload, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        _register_file("report", report_file)

        for key, svg_text in sorted(svg_outputs.items()):
            stem = key.removesuffix("_plot")
            svg_file = out_path / f"{stem}.svg"
            svg_file.write_text(svg_text, encoding="utf-8")
            _register_file(key, svg_file)

        if dataset is not None:
            import hpfracc as hp

            ds_file = out_path / "dataset.npz"
            hp.data.save_synthetic_dataset(ds_file, dataset)
            _register_file("dataset", ds_file)

    manifest = ExperimentManifest(
        config=config,
        provenance=provenance,
        config_sha256=config_hash,
        status="completed",
        summary=summary,
        artifacts=artifacts,
        artifact_sha256=artifact_sha256,
        disclaimer=NON_CLINICAL_DISCLAIMER,
    )

    if output_dir is not None or manifest_path is not None:
        target_manifest = (
            Path(manifest_path)
            if manifest_path is not None
            else Path(output_dir) / "manifest.json"  # type: ignore[arg-type]
        )
        manifest.save(target_manifest)

    return manifest
