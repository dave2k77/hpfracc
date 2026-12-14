from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import hpfracc as hp

ROOT = Path(__file__).resolve().parents[2]

PROJECT_FILES = (
    (
        "HPFRACC_Project_01_Anomalous_Network_Flow.tex",
        "HPFRACC_Project_01_Anomalous_Network_Flow.pdf",
        "project_01_anomalous_network_flow.py",
    ),
    (
        "HPFRACC_Project_02_LeadField_Criticality_Bias.tex",
        "HPFRACC_Project_02_LeadField_Criticality_Bias.pdf",
        "project_02_leadfield_criticality_bias.py",
    ),
    (
        "HPFRACC_Project_03_Graded_Mesh_History_Compression.tex",
        "HPFRACC_Project_03_Graded_Mesh_History_Compression.pdf",
        "project_03_graded_mesh_history_compression.py",
    ),
    (
        "HPFRACC_Project_04_SciML_Neural_FODE_fPINN.tex",
        "HPFRACC_Project_04_SciML_Neural_FODE_fPINN.pdf",
        "project_04_sciml_neural_fode_fpinn.py",
    ),
    (
        "HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.tex",
        "HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.pdf",
        "project_05_bayesian_identifiability_hmc_sbc.py",
    ),
)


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


def test_project_walkthroughs_registered_and_consistent() -> None:
    mkdocs_text = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    index_page = ROOT / "docs/projects/index.md"
    assert index_page.is_file()
    assert "projects/index.md" in mkdocs_text
    assert (ROOT / "scripts/build_project_pdfs.py").is_file()

    latex_dir = ROOT / "docs/projects/latex"
    sol_dir = latex_dir / "solutions"
    pdf_dir = ROOT / "docs/projects/pdf"
    proj_sty = latex_dir / "hpfracc_project_common.sty"
    assert proj_sty.is_file()

    sym_pattern = re.compile(
        r"\b(hp(?:\.[A-Za-z_]\w*)+|hpfracc(?:\.[A-Za-z_]\w*)+)\b"
    )
    md_pattern = re.compile(
        r"`(hp(?:\.[A-Za-z_]\w*)+|hpfracc(?:\.[A-Za-z_]\w*)+)`"
    )
    texttt_pattern = re.compile(r"\\texttt\{([^}]*)\}")

    missing: dict[str, dict[str, str]] = {}
    index_text = index_page.read_text(encoding="utf-8")
    md_names = set(md_pattern.findall(index_text))
    assert md_names
    md_missing: dict[str, str] = {}
    for name in sorted(md_names):
        try:
            _resolve_dotted_name(name)
        except Exception as exc:  # pragma: no cover
            md_missing[name] = repr(exc)
    if md_missing:
        missing["docs/projects/index.md"] = md_missing

    combined_tex_chunks = [proj_sty.read_text(encoding="utf-8")]
    for tex_name, pdf_name, sol_name in PROJECT_FILES:
        tex_path = latex_dir / tex_name
        pdf_path = pdf_dir / pdf_name
        sol_path = sol_dir / sol_name
        assert tex_path.is_file(), tex_name
        assert pdf_path.is_file(), pdf_name
        assert sol_path.is_file(), sol_name
        assert pdf_name in index_text, pdf_name

        pdf_bytes = pdf_path.read_bytes()
        assert pdf_bytes.startswith(b"%PDF-"), pdf_name
        assert len(pdf_bytes) > 50_000, pdf_name

        sol_src = sol_path.read_text(encoding="utf-8")
        ast.parse(sol_src, filename=str(sol_path))
        long_lines = [
            (idx + 1, len(line))
            for idx, line in enumerate(sol_src.splitlines())
            if len(line) > 84
        ]
        assert not long_lines, f"{sol_name} exceeded 84 chars: {long_lines}"

        raw_tex = tex_path.read_text(encoding="utf-8")
        combined_tex_chunks.append(raw_tex)
        tex_names: set[str] = set()
        for body in texttt_pattern.findall(raw_tex):
            unescaped = body.replace(r"\_", "_")
            tex_names.update(sym_pattern.findall(unescaped))
        assert tex_names, tex_name
        tex_missing: dict[str, str] = {}
        for name in sorted(tex_names):
            try:
                _resolve_dotted_name(name)
            except Exception as exc:  # pragma: no cover
                tex_missing[name] = repr(exc)
        if tex_missing:
            missing[tex_name] = tex_missing

    assert missing == {}

    combined_tex = " ".join(
        " ".join(combined_tex_chunks).replace(r"\_", "_").lower().split()
    )
    cleaned_index = re.sub(r"(?m)^>\s*", "", index_text)
    norm_index = " ".join(cleaned_index.lower().split())
    for phrase in (
        "domain-model-guardrails.md",
        "research software only",
        "model- and measurement-relative",
        "provisional",
        "experimental",
    ):
        assert phrase in norm_index, f"Missing guardrail in index.md: {phrase}"
        assert phrase in combined_tex, f"Missing guardrail in LaTeX: {phrase}"
