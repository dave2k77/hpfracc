"""Build PDF editions of the HPFRACC Research Project Walkthroughs via XeLaTeX."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pygments import highlight
from pygments.formatters import LatexFormatter
from pygments.lexers import BashLexer, PythonLexer, TextLexer

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECTS_LATEX_DIR = REPO_ROOT / "docs" / "projects" / "latex"
SOLUTIONS_DIR = PROJECTS_LATEX_DIR / "solutions"
GUIDES_LATEX_DIR = REPO_ROOT / "docs" / "guides" / "latex"


@dataclass(frozen=True, slots=True)
class LatexProjectSpec:
    """Identifier, source TeX file, and output PDF filename for one project."""

    project_id: str
    tex_name: str
    output_name: str


PROJECT_SPECS: tuple[LatexProjectSpec, ...] = (
    LatexProjectSpec(
        project_id="01",
        tex_name="HPFRACC_Project_01_Anomalous_Network_Flow.tex",
        output_name="HPFRACC_Project_01_Anomalous_Network_Flow.pdf",
    ),
    LatexProjectSpec(
        project_id="02",
        tex_name="HPFRACC_Project_02_LeadField_Criticality_Bias.tex",
        output_name="HPFRACC_Project_02_LeadField_Criticality_Bias.pdf",
    ),
    LatexProjectSpec(
        project_id="03",
        tex_name="HPFRACC_Project_03_Graded_Mesh_History_Compression.tex",
        output_name="HPFRACC_Project_03_Graded_Mesh_History_Compression.pdf",
    ),
    LatexProjectSpec(
        project_id="04",
        tex_name="HPFRACC_Project_04_SciML_Neural_FODE_fPINN.tex",
        output_name="HPFRACC_Project_04_SciML_Neural_FODE_fPINN.pdf",
    ),
    LatexProjectSpec(
        project_id="05",
        tex_name="HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.tex",
        output_name="HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.pdf",
    ),
)


def _read_package_metadata() -> tuple[str, str]:
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    version = str(pyproject["project"]["version"])
    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    date_match = re.search(r"^date-released:\s*(\S+)$", citation, re.MULTILINE)
    release_date = date_match.group(1) if date_match else "2026-12-10"
    return version, release_date


def _find_xelatex() -> str:
    resolved = shutil.which("xelatex")
    if resolved:
        return resolved
    raise FileNotFoundError(
        "xelatex is required to compile the HPFRACC project PDFs."
    )


def _prepare_pygments_artifacts(build_dir: Path) -> None:
    """Render Pygments style macros and syntax-highlighted solution files."""
    pyg_dir = build_dir / "pygments"
    pyg_dir.mkdir(parents=True, exist_ok=True)
    formatter = LatexFormatter(
        style="friendly",
        verboptions=r"fontsize=\footnotesize,baselinestretch=1.04",
    )
    (pyg_dir / "pygments_style.tex").write_text(
        formatter.get_style_defs(),
        encoding="utf-8",
    )

    if not SOLUTIONS_DIR.is_dir():
        return

    for sol_path in sorted(SOLUTIONS_DIR.iterdir()):
        if not sol_path.is_file():
            continue
        suffix = sol_path.suffix.lower()
        if suffix == ".py":
            lexer = PythonLexer()
        elif suffix == ".sh":
            lexer = BashLexer()
        else:
            lexer = TextLexer()
        rendered = highlight(
            sol_path.read_text(encoding="utf-8"),
            lexer,
            formatter,
        )
        (pyg_dir / f"{sol_path.name}.tex").write_text(
            rendered,
            encoding="utf-8",
        )


def _write_release_meta(build_dir: Path, version: str, release_date: str) -> None:
    meta = (
        f"\\renewcommand{{\\hpversion}}{{{version}}}\n"
        f"\\renewcommand{{\\hpreleasedate}}{{{release_date}}}\n"
    )
    (build_dir / "hpfracc_release_meta.tex").write_text(meta, encoding="utf-8")


def _compile_project(
    spec: LatexProjectSpec,
    *,
    xelatex_bin: str,
    build_dir: Path,
    output_dir: Path,
) -> Path:
    tex_path = PROJECTS_LATEX_DIR / spec.tex_name
    if not tex_path.is_file():
        raise FileNotFoundError(f"Missing LaTeX project source: {tex_path}")

    env = os.environ.copy()
    existing_inputs = env.get("TEXINPUTS", "")
    env["TEXINPUTS"] = (
        f"{build_dir}:{PROJECTS_LATEX_DIR}:{GUIDES_LATEX_DIR}:{existing_inputs}"
    )

    cmd = [
        xelatex_bin,
        "-interaction=nonstopmode",
        "-halt-on-error",
        f"-output-directory={build_dir}",
        str(tex_path),
    ]
    for pass_num in (1, 2):
        completed = subprocess.run(
            cmd,
            cwd=str(build_dir),
            env=env,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            tail = "\n".join(completed.stdout.splitlines()[-35:])
            raise RuntimeError(
                f"XeLaTeX failed on {spec.tex_name} (pass {pass_num}):\n{tail}"
            )

    stem = Path(spec.tex_name).stem
    built_pdf = build_dir / f"{stem}.pdf"
    log_path = build_dir / f"{stem}.log"
    if not built_pdf.is_file():
        raise FileNotFoundError(f"Expected compiled PDF missing: {built_pdf}")

    if log_path.is_file():
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        if "There were undefined references" in log_text:
            raise RuntimeError(f"Undefined LaTeX references in {spec.tex_name}.")
        overfull = re.findall(r"Overfull \\hbox \([^\n]+", log_text)
        if overfull:
            print(f"Warning ({spec.tex_name}): {len(overfull)} overfull hbox(es):")
            for item in overfull[:12]:
                print(" ", item)

    output_dir.mkdir(parents=True, exist_ok=True)
    dest_pdf = (output_dir / spec.output_name).resolve()
    shutil.copy2(built_pdf, dest_pdf)
    return dest_pdf


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for compiling the HPFRACC project walkthrough PDFs."""
    parser = argparse.ArgumentParser(
        description="Compile PDF editions of HPFRACC Research Project Walkthroughs."
    )
    parser.add_argument(
        "--project",
        nargs="*",
        choices=[spec.project_id for spec in PROJECT_SPECS],
        default=None,
        help="Optional project IDs to build (default: all).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "projects" / "pdf",
        help="Destination directory for compiled PDFs (default: docs/projects/pdf).",
    )
    args = parser.parse_args(argv)

    selected = (
        [s for s in PROJECT_SPECS if s.project_id in set(args.project)]
        if args.project
        else list(PROJECT_SPECS)
    )
    xelatex_bin = _find_xelatex()
    version, release_date = _read_package_metadata()

    with tempfile.TemporaryDirectory(prefix="hpfracc_proj_latex_") as tmpdir:
        build_dir = Path(tmpdir)
        _write_release_meta(build_dir, version, release_date)
        _prepare_pygments_artifacts(build_dir)
        for spec in selected:
            dest_pdf = _compile_project(
                spec,
                xelatex_bin=xelatex_bin,
                build_dir=build_dir,
                output_dir=args.output_dir,
            )
            size_kib = dest_pdf.stat().st_size / 1024.0
            print(f"Built {dest_pdf} ({size_kib:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
