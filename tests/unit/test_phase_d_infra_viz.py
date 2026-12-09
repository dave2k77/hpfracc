from __future__ import annotations

import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import hpfracc as hp

ROOT = Path(__file__).resolve().parents[2]


def _assert_valid_svg(svg_text: str) -> None:
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")
    assert "non-clinical" in svg_text.lower() or "research" in svg_text.lower()


class _FakeAxes:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def plot(self, *args: object, **kwargs: object) -> None:
        self.calls.append("plot")

    def loglog(self, *args: object, **kwargs: object) -> None:
        self.calls.append("loglog")

    def fill_between(self, *args: object, **kwargs: object) -> None:
        self.calls.append("fill_between")

    def imshow(self, *args: object, **kwargs: object) -> None:
        self.calls.append("imshow")

    def hist(self, *args: object, **kwargs: object) -> None:
        self.calls.append("hist")

    def axvline(self, *args: object, **kwargs: object) -> None:
        self.calls.append("axvline")

    def bar(self, *args: object, **kwargs: object) -> None:
        self.calls.append("bar")

    def barh(self, *args: object, **kwargs: object) -> None:
        self.calls.append("barh")

    def set_title(self, title: str) -> None:
        self.calls.append(f"title:{title}")

    def set_xlabel(self, label: str) -> None:
        self.calls.append(f"xlabel:{label}")

    def set_ylabel(self, label: str) -> None:
        self.calls.append(f"ylabel:{label}")

    def legend(self) -> None:
        self.calls.append("legend")


def test_experiment_config_roundtrip_and_validation(tmp_path: Path) -> None:
    cfg = hp.config.ExperimentConfig(
        name="demo_exp",
        workflow="fode_recovery",
        seed=7,
        parameters={"n_steps": 21, "lr": 0.05},
        solver_config={"order": 0.75, "dtype": "float32"},
        description="Deterministic FODE recovery config.",
        tags=("unit", "phase-d"),
    )
    cfg_path = tmp_path / "nested" / "config.json"
    cfg.save(cfg_path)
    loaded = hp.config.ExperimentConfig.load(cfg_path)
    assert loaded == cfg
    assert loaded.config_sha256() == cfg.config_sha256()
    meta = cfg.to_metadata()
    assert meta.name == "demo_exp"
    assert meta.tags == ("unit", "phase-d")

    with pytest.raises(ValueError, match="seed"):
        hp.config.ExperimentConfig(name="bad", workflow="fode_recovery", seed=True)
    with pytest.raises(ValueError, match="finite"):
        hp.config.ExperimentConfig(
            name="bad", workflow="fode_recovery", parameters={"x": float("nan")}
        )
    with pytest.raises(ValueError, match="non-empty"):
        hp.config.ExperimentConfig(name="   ", workflow="fode_recovery")


def test_run_experiment_fode_recovery_deterministic_and_verified(
    tmp_path: Path, enable_x64
) -> None:
    del enable_x64
    cfg = hp.config.ExperimentConfig(
        name="fode_det",
        workflow="fode_recovery",
        seed=3,
        parameters={"n_steps": 21, "train_steps": 50, "lr": 0.08},
        solver_config={"order": 0.75, "dtype": "float32"},
    )
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    m1 = hp.config.run_experiment(cfg, output_dir=out1)
    m2 = hp.config.run_experiment(cfg, output_dir=out2)

    assert m1.summary["dtype"] == "float32"
    assert m1.summary["final_loss"] < m1.summary["initial_loss"]
    assert abs(m1.summary["estimated_rate"] - m1.summary["true_rate"]) < 0.2
    assert m1.summary == m2.summary
    assert m1.disclaimer == hp.brain.NON_CLINICAL_DISCLAIMER
    assert hp.config.verify_manifest(out1 / "manifest.json")["valid"] is True

    # Tamper with an artifact and verify hash mismatch detection.
    report_path = out1 / "report.json"
    report_path.write_text('{"tampered": true}\n', encoding="utf-8")
    tampered_check = hp.config.verify_manifest(out1 / "manifest.json")
    assert tampered_check["valid"] is False
    assert tampered_check["hash_mismatches"] == ["report"]

    # Remove an artifact and verify missing artifact detection.
    report_path.unlink()
    missing_check = hp.config.verify_manifest(out1 / "manifest.json")
    assert missing_check["valid"] is False
    assert missing_check["missing_artifacts"] == ["report"]


def test_run_experiment_probabilistic_and_phantom_preserve_float32(
    tmp_path: Path, enable_x64
) -> None:
    del enable_x64
    vi_cfg = hp.config.ExperimentConfig(
        name="vi_hmc_unit",
        workflow="probabilistic_vi_hmc",
        seed=11,
        parameters={
            "n_steps": 11,
            "vi_steps": 60,
            "vi_mc_samples": 8,
            "vi_posterior_samples": 64,
            "hmc_samples": 40,
            "hmc_warmup": 30,
            "hmc_chains": 2,
            "step_size": 0.01,
            "n_leapfrog": 3,
        },
        solver_config={"order": 0.75, "dtype": "float32"},
    )
    vi_dir = tmp_path / "vi_hmc"
    vi_manifest = hp.config.run_experiment(vi_cfg, output_dir=vi_dir)
    assert vi_manifest.summary["dtype"] == "float32"
    assert (vi_dir / "posterior.svg").is_file()
    assert (vi_dir / "trajectory.svg").is_file()
    assert hp.config.verify_manifest(vi_dir / "manifest.json")["valid"] is True

    phantom_cfg = hp.config.ExperimentConfig(
        name="phantom_unit",
        workflow="phantom_criticality",
        seed=19,
        parameters={
            "n_nodes": 6,
            "n_modules": 2,
            "n_channels": 4,
            "n_steps": 65,
            "t_end": 3.2,
            "trials_per_regime": 1,
            "min_avalanches": 3,
            "save_dataset": True,
        },
        solver_config={"order": 0.8, "dtype": "float32"},
    )
    ph_dir = tmp_path / "phantom"
    ph_manifest = hp.config.run_experiment(phantom_cfg, output_dir=ph_dir)
    assert ph_manifest.summary["dtype"] == "float32"
    assert set(ph_manifest.summary["regimes"]) == {
        "subcritical",
        "near_critical",
        "supercritical",
    }
    assert "dataset" in ph_manifest.artifacts
    ds = hp.data.load_synthetic_dataset(ph_dir / "dataset.npz")
    assert ds.signals.dtype == jnp.float32
    assert hp.config.verify_manifest(ph_dir / "manifest.json")["valid"] is True

    with pytest.raises(ValueError, match="Unknown workflow"):
        hp.config.run_experiment(
            hp.config.ExperimentConfig(name="unknown", workflow="does_not_exist")
        )


def test_checked_in_experiment_manifests_verify() -> None:
    for stem in ("fode_vi_hmc_mvp", "phantom_criticality_mvp"):
        cfg = hp.config.ExperimentConfig.load(
            ROOT / "experiments" / "configs" / f"{stem}.json"
        )
        manifest_path = ROOT / "experiments" / "manifests" / f"{stem}.manifest.json"
        manifest = hp.config.ExperimentManifest.load(manifest_path)
        assert manifest.config_sha256 == cfg.config_sha256()
        verification = hp.config.verify_manifest(manifest_path)
        assert verification["valid"] is True, (stem, verification)


def test_cli_subcommands(tmp_path: Path, capsys) -> None:
    assert hp.cli.main(["info"]) == 0
    info_out = json.loads(capsys.readouterr().out)
    assert info_out["package_version"] == hp.__version__
    assert info_out["backend"] == "jax"

    cfg_path = tmp_path / "cli_cfg.json"
    hp.config.ExperimentConfig(
        name="cli_fode",
        workflow="fode_recovery",
        seed=5,
        parameters={"n_steps": 17, "train_steps": 30},
    ).save(cfg_path)

    out_dir = tmp_path / "cli_out"
    assert (
        hp.cli.main(["run-experiment", str(cfg_path), "--output-dir", str(out_dir)])
        == 0
    )
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["name"] == "cli_fode"
    manifest_file = out_dir / "manifest.json"
    assert manifest_file.is_file()

    assert hp.cli.main(["verify-manifest", str(manifest_file)]) == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["valid"] is True

    # Tamper manifest hash -> exit 1
    payload = json.loads(manifest_file.read_text(encoding="utf-8"))
    payload["config_sha256"] = "0" * 64
    manifest_file.write_text(json.dumps(payload), encoding="utf-8")
    assert hp.cli.main(["verify-manifest", str(manifest_file)]) == 1
    capsys.readouterr()

    # Invalid config path -> exit 2
    assert hp.cli.main(["run-experiment", str(tmp_path / "missing.json")]) == 2
    capsys.readouterr()

    # Criticality validation suite through CLI
    assert hp.cli.main(["validate", "--suite", "criticality"]) == 0
    val_csv = capsys.readouterr().out
    assert "regime_control_activity" in val_csv


def test_viz_helpers_svg_export_and_matplotlib_hooks(tmp_path: Path) -> None:
    ax_traj = _FakeAxes()
    t = [0.0, 0.5, 1.0, 1.5]
    art_traj = hp.viz.plot_trajectory(
        t,
        [[1.0, 0.8, 0.6, 0.5], [1.0, 0.9, 0.75, 0.65]],
        labels=["target", "pred"],
        lower=[0.9, 0.7, 0.5, 0.4],
        upper=[1.1, 1.0, 0.8, 0.7],
        title="Test <Traj>",
        ax=ax_traj,
    )
    _assert_valid_svg(art_traj.svg)
    assert "fill_between" in ax_traj.calls
    assert "legend" in ax_traj.calls
    saved_svg = art_traj.save(tmp_path / "traj.svg")
    assert saved_svg.read_text(encoding="utf-8") == art_traj.svg
    json.dumps(art_traj.to_dict(include_svg=True), allow_nan=False)

    ax_spec = _FakeAxes()
    freqs = [0.5, 1.0, 2.0, 4.0]
    psd = [10.0, 4.0, 1.5, 0.5]
    art_spec = hp.viz.plot_spectrum(
        freqs, psd, slope_fit=-1.5, log_scale=True, ax=ax_spec
    )
    _assert_valid_svg(art_spec.svg)
    assert "loglog" in ax_spec.calls

    conn = hp.brain.random_modular(
        6, n_modules=2, rng_key=jax.random.PRNGKey(0), target_spectral_radius=1.0
    )
    ax_conn = _FakeAxes()
    art_conn = hp.viz.plot_connectome(conn, ax=ax_conn)
    _assert_valid_svg(art_conn.svg)
    assert art_conn.metadata["module_boundaries"] >= 1
    assert "imshow" in ax_conn.calls

    samples = [-0.9, -0.82, -0.80, -0.78, -0.75, -0.81, -0.79, -0.83]
    ax_post = _FakeAxes()
    art_post = hp.viz.plot_posterior(
        samples, bins=6, reference_value=-0.8, credible_mass=0.9, ax=ax_post
    )
    _assert_valid_svg(art_post.svg)
    assert "hist" in ax_post.calls
    assert "axvline" in ax_post.calls

    ax_bench = _FakeAxes()
    art_bench_v = hp.viz.plot_benchmark(
        ["cpu", "gpu"], [17.4, 0.34], errors=[0.5, 0.02], ax=ax_bench
    )
    _assert_valid_svg(art_bench_v.svg)
    assert "bar" in ax_bench.calls

    ax_bench_h = _FakeAxes()
    art_bench_h = hp.viz.plot_benchmark(
        ["cpu", "gpu"], [17.4, 0.34], horizontal=True, ax=ax_bench_h
    )
    _assert_valid_svg(art_bench_h.svg)
    assert "barh" in ax_bench_h.calls

    # Degenerate constant trajectories and posteriors stay valid
    _assert_valid_svg(hp.viz.plot_trajectory([0.0, 1.0], [1.0, 1.0]).svg)
    _assert_valid_svg(hp.viz.plot_posterior([0.5, 0.5, 0.5]).svg)

    with pytest.raises(ValueError):
        hp.viz.plot_trajectory([0.0, 1.0], [1.0, float("nan")])
    with pytest.raises(ValueError):
        hp.viz.plot_posterior([0.1, 0.2], credible_mass=1.0)


def test_phase_d_metadata_cli_and_viz_do_not_load_jax() -> None:
    script = """
import importlib.abc
import json
import sys

class NoJax(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "jax" or fullname.startswith("jax."):
            raise ModuleNotFoundError("JAX deliberately unavailable", name=fullname)

sys.meta_path.insert(0, NoJax())
import hpfracc as hp

cfg = hp.config.ExperimentConfig(name="lazy", workflow="fode_recovery", seed=1)
json.dumps(cfg.to_dict(), allow_nan=False)
parser = hp.cli.build_parser()
assert parser.prog == "hpfracc"

for art in (
    hp.viz.plot_trajectory([0.0, 1.0], [0.0, 1.0]),
    hp.viz.plot_spectrum([1.0, 2.0], [4.0, 1.0]),
    hp.viz.plot_connectome([[0.0, 0.5], [0.5, 0.0]]),
    hp.viz.plot_posterior([0.1, 0.2, 0.3]),
    hp.viz.plot_benchmark(["a", "b"], [1.0, 2.0]),
):
    json.dumps(art.to_dict(include_svg=True), allow_nan=False)

assert "jax" not in sys.modules
try:
    hp.cli.main(["info"])
except ModuleNotFoundError as exc:
    assert exc.name == "jax"
else:
    raise AssertionError("CLI info subcommand should request JAX lazily")
"""
    subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
