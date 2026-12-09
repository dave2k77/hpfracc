from __future__ import annotations

import importlib
import json
import re
from pathlib import Path

import hpfracc as hp
from benchmarks.inference import suite as inference_suite
from benchmarks.scaling import suite as scaling_suite

ROOT = Path(__file__).resolve().parents[2]


def _resolve_dotted_name(name: str) -> object:
    parts = name.split(".")
    if parts[0] == "hp":
        obj: object = hp
        parts = parts[1:]
    else:
        obj = importlib.import_module(parts[0])
        parts = parts[1:]

    dotted_so_far = "hpfracc"
    for part in parts:
        if hasattr(obj, part):
            obj = getattr(obj, part)
        else:
            dotted_so_far = f"{dotted_so_far}.{part}"
            obj = importlib.import_module(dotted_so_far)
            continue
        dotted_so_far = f"{dotted_so_far}.{part}"
    return obj


def test_inference_benchmark_suite_quick_check_and_json(capsys) -> None:
    assert inference_suite.main(["--check", "--quick"]) == 0
    csv_out = capsys.readouterr().out
    assert "vi_linear_fode" in csv_out
    assert "hmc_linear_fode" in csv_out
    assert "sbc_conjugate_normal" in csv_out

    assert inference_suite.main(["--check", "--json", "--quick"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provenance"]["package_version"] == hp.__version__
    assert payload["disclaimer"] == hp.brain.NON_CLINICAL_DISCLAIMER
    assert len(payload["rows"]) == 3
    assert all(row["passed"] is True for row in payload["rows"])
    assert len(payload["details"]) == 3
    assert all(detail["dtype"] == "float32" for detail in payload["details"])


def test_scaling_benchmark_suite_quick_check_and_json(capsys) -> None:
    assert scaling_suite.main(["--check", "--quick"]) == 0
    csv_out = capsys.readouterr().out
    assert "sequence_caputo_fft" in csv_out
    assert "sequence_caputo_soe" in csv_out
    assert "node_phantom_brain" in csv_out
    assert "batching_vmap_solver" in csv_out

    assert scaling_suite.main(["--check", "--json", "--quick"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["provenance"]["package_version"] == hp.__version__
    assert payload["disclaimer"] == hp.brain.NON_CLINICAL_DISCLAIMER
    assert len(payload["rows"]) == 4
    assert all(row["passed"] is True for row in payload["rows"])
    batch_row = next(
        row for row in payload["rows"] if row["case"] == "batching_vmap_solver"
    )
    assert batch_row["value"] > 1.0
    for rec in payload["records"]:
        assert rec["compile_ms"] > 0.0
        assert rec["steady_ms"] > 0.0
        assert rec["ru_maxrss_kib"] > 0
        assert rec["tracemalloc_peak_bytes"] >= 0


def test_cli_validate_supports_inference_and_scaling(capsys) -> None:
    parser = hp.cli.build_parser()
    for suite_name in ("numerical", "criticality", "inference", "scaling", "all"):
        parsed = parser.parse_args(["validate", "--suite", suite_name])
        assert parsed.suite == suite_name

    assert hp.cli.main(["validate", "--suite", "scaling"]) == 0
    csv_out = capsys.readouterr().out
    assert "batching_vmap_solver" in csv_out


def test_api_reference_public_dotted_names_exist() -> None:
    reference = (ROOT / "docs/api/reference.md").read_text(encoding="utf-8")
    documented_names = set(
        re.findall(r"`(hp(?:\.[A-Za-z_]\w*)+|hpfracc(?:\.[A-Za-z_]\w*)+)`", reference)
    )
    assert documented_names

    missing: dict[str, str] = {}
    for name in sorted(documented_names):
        try:
            _resolve_dotted_name(name)
        except Exception as exc:  # pragma: no cover
            missing[name] = repr(exc)
    assert missing == {}

    for ns in hp.__all__:
        assert f"`hp.{ns}`" in reference


def test_tutorials_and_reference_registered_in_mkdocs() -> None:
    mkdocs_text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    required_pages = (
        "api/reference.md",
        "tutorials/index.md",
        "tutorials/fractional_operators_and_solvers.md",
        "tutorials/sciml_and_bayesian_inference.md",
        "tutorials/phantom_brain_and_reproducibility.md",
    )
    for rel_path in required_pages:
        assert (ROOT / "docs" / rel_path).is_file()
        assert rel_path in mkdocs_text

    phantom_tutorial = (
        (ROOT / "docs/tutorials/phantom_brain_and_reproducibility.md")
        .read_text(encoding="utf-8")
        .lower()
    )
    assert "domain-model-guardrails.md" in phantom_tutorial
    assert "model- and measurement-relative" in phantom_tutorial
    assert "no biological or clinical" in phantom_tutorial
