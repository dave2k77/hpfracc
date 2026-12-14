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


def test_user_manuals_registered_and_consistent() -> None:
    mkdocs_text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    guide_index = ROOT / "docs/guides/index.md"
    assert guide_index.is_file()
    assert "guides/index.md" in mkdocs_text
    assert not (ROOT / "docs/guides/biomedical_researcher_manual.md").exists()
    assert not (ROOT / "docs/guides/computational_scientist_manual.md").exists()

    latex_dir = ROOT / "docs/guides/latex"
    assert (latex_dir / "hpfracc_manual_common.sty").is_file()
    tex_files = (
        latex_dir / "HPFRACC_Biomedical_Researcher_Manual.tex",
        latex_dir / "HPFRACC_Computational_Scientist_Manual.tex",
    )
    for tex_path in tex_files:
        assert tex_path.is_file(), str(tex_path)

    snippet_dir = latex_dir / "snippets"
    expected_snippets = (
        "biomed_ch2_provenance.py",
        "biomed_ch3_relaxation.py",
        "biomed_ch4_phantom.py",
        "biomed_ch5_criticality.py",
        "biomed_ch6_inference.py",
        "biomed_ch7_cli.sh",
        "comp_ch2_operators.py",
        "comp_ch3_solvers.py",
        "comp_ch5_pinn_hmc.py",
        "comp_ch6_validation.sh",
        "comp_ch6_manifest.py",
    )
    for snippet_name in expected_snippets:
        assert (snippet_dir / snippet_name).is_file(), snippet_name

    sym_pattern = re.compile(
        r"\b(hp(?:\.[A-Za-z_]\w*)+|hpfracc(?:\.[A-Za-z_]\w*)+)\b"
    )
    md_pattern = re.compile(
        r"`(hp(?:\.[A-Za-z_]\w*)+|hpfracc(?:\.[A-Za-z_]\w*)+)`"
    )
    texttt_pattern = re.compile(r"\\texttt\{([^}]*)\}")

    missing: dict[str, dict[str, str]] = {}
    md_names = set(md_pattern.findall(guide_index.read_text(encoding="utf-8")))
    assert md_names
    md_missing: dict[str, str] = {}
    for name in sorted(md_names):
        try:
            _resolve_dotted_name(name)
        except Exception as exc:  # pragma: no cover
            md_missing[name] = repr(exc)
    if md_missing:
        missing["docs/guides/index.md"] = md_missing

    for tex_path in tex_files:
        raw_tex = tex_path.read_text(encoding="utf-8")
        tex_names: set[str] = set()
        for body in texttt_pattern.findall(raw_tex):
            unescaped = body.replace(r"\_", "_")
            tex_names.update(sym_pattern.findall(unescaped))
        assert tex_names, tex_path.name
        page_missing: dict[str, str] = {}
        for name in sorted(tex_names):
            try:
                _resolve_dotted_name(name)
            except Exception as exc:  # pragma: no cover
                page_missing[name] = repr(exc)
        if page_missing:
            missing[tex_path.name] = page_missing
    assert missing == {}

    raw_biomed = "\n".join(
        (
            (latex_dir / "hpfracc_manual_common.sty").read_text(encoding="utf-8"),
            tex_files[0].read_text(encoding="utf-8"),
        )
    )
    biomed_text = " ".join(raw_biomed.replace(r"\_", "_").lower().split())
    assert "domain-model-guardrails.md" in biomed_text
    assert "research software only" in biomed_text
    assert "model- and measurement-relative" in biomed_text
    assert "provisional" in biomed_text
    assert "experimental" in biomed_text

    pdf_dir = ROOT / "docs/guides/pdf"
    for pdf_name in (
        "HPFRACC_Biomedical_Researcher_Manual.pdf",
        "HPFRACC_Computational_Scientist_Manual.pdf",
    ):
        pdf_path = pdf_dir / pdf_name
        assert pdf_path.is_file(), pdf_name
        data = pdf_path.read_bytes()
        assert data.startswith(b"%PDF-"), pdf_name
        assert len(data) > 50_000, pdf_name

