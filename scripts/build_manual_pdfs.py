"""Build publication-grade PDF editions of the HPFRACC User Manuals via XeLaTeX."""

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
LATEX_DIR = REPO_ROOT / "docs" / "guides" / "latex"
SNIPPETS_DIR = LATEX_DIR / "snippets"


@dataclass(frozen=True, slots=True)
class LatexManualSpec:
    """Source TeX file and output PDF filename for one manual."""

    tex_name: str
    output_name: str


MANUAL_SPECS: tuple[LatexManualSpec, ...] = (
    LatexManualSpec(
        tex_name="HPFRACC_Biomedical_Researcher_Manual.tex",
        output_name="HPFRACC_Biomedical_Researcher_Manual.pdf",
    ),
    LatexManualSpec(
        tex_name="HPFRACC_Computational_Scientist_Manual.tex",
        output_name="HPFRACC_Computational_Scientist_Manual.pdf",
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
        "xelatex is required to compile the HPFRACC LaTeX user manuals."
    )


def _prepare_pygments_artifacts(build_dir: Path) -> None:
    """Render Pygments LaTeX macro definitions and highlighted snippet files."""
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

    for snippet_path in sorted(SNIPPETS_DIR.iterdir()):
        if not snippet_path.is_file():
            continue
        suffix = snippet_path.suffix.lower()
        if suffix == ".py":
            lexer = PythonLexer()
        elif suffix == ".sh":
            lexer = BashLexer()
        else:
            lexer = TextLexer()
        rendered = highlight(
            snippet_path.read_text(encoding="utf-8"),
            lexer,
            formatter,
        )
        (pyg_dir / f"{snippet_path.name}.tex").write_text(
            rendered,
            encoding="utf-8",
        )


def _write_release_meta(build_dir: Path, version: str, release_date: str) -> None:
    meta = (
        f"\\renewcommand{{\\hpversion}}{{{version}}}\n"
        f"\\renewcommand{{\\hpreleasedate}}{{{release_date}}}\n"
    )
    (build_dir / "hpfracc_release_meta.tex").write_text(meta, encoding="utf-8")


def _compile_manual(
    spec: LatexManualSpec,
    *,
    xelatex_bin: str,
    build_dir: Path,
    output_dir: Path,
) -> Path:
    tex_path = LATEX_DIR / spec.tex_name
    if not tex_path.is_file():
        raise FileNotFoundError(f"Missing LaTeX manual source: {tex_path}")

    env = os.environ.copy()
    existing_inputs = env.get("TEXINPUTS", "")
    env["TEXINPUTS"] = f"{build_dir}:{LATEX_DIR}:{existing_inputs}"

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
            for item in overfull[:5]:
                print(" ", item)

    output_dir.mkdir(parents=True, exist_ok=True)
    dest_pdf = (output_dir / spec.output_name).resolve()
    shutil.copy2(built_pdf, dest_pdf)
    return dest_pdf


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for compiling the HPFRACC LaTeX user manuals."""
    parser = argparse.ArgumentParser(
        description="Compile PDF editions of the HPFRACC LaTeX User Manuals."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "docs" / "guides" / "pdf",
        help="Destination directory for compiled PDFs (default: docs/guides/pdf).",
    )
    args = parser.parse_args(argv)

    xelatex_bin = _find_xelatex()
    version, release_date = _read_package_metadata()

    with tempfile.TemporaryDirectory(prefix="hpfracc_latex_") as tmpdir:
        build_dir = Path(tmpdir)
        _write_release_meta(build_dir, version, release_date)
        _prepare_pygments_artifacts(build_dir)
        for spec in MANUAL_SPECS:
            dest_pdf = _compile_manual(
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
