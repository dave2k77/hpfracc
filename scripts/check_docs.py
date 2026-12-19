"""Audit built MkDocs documentation against nav, links, PDFs, math, and search."""

from __future__ import annotations

import json
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

import yaml

REQUIRED_PDFS = (
    "guides/pdf/HPFRACC_Biomedical_Researcher_Manual.pdf",
    "guides/pdf/HPFRACC_Computational_Scientist_Manual.pdf",
    "projects/pdf/HPFRACC_Project_01_Anomalous_Network_Flow.pdf",
    "projects/pdf/HPFRACC_Project_02_LeadField_Criticality_Bias.pdf",
    "projects/pdf/HPFRACC_Project_03_Graded_Mesh_History_Compression.pdf",
    "projects/pdf/HPFRACC_Project_04_SciML_Neural_FODE_fPINN.pdf",
    "projects/pdf/HPFRACC_Project_05_Bayesian_Identifiability_HMC_SBC.pdf",
)

MATH_PAGES = (
    "theory/operators",
    "theory/solvers",
    "theory/probabilistic",
    "theory/brain_models",
    "theory/criticality_metrics",
    "projects",
)

REQUIRED_API_SYMBOLS = (
    "caputo",
    "PredictorCorrector",
    "simulate_volterra_fsde",
    "TwoStageSynapticFilter",
)


class Page(HTMLParser):
    """Lightweight HTML scanner extracting heading counts, IDs, and anchors."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []
        self.h1 = 0
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        element_id = attr_map.get("id")
        if element_id:
            self.ids.add(element_id)
        if tag == "h1":
            self.h1 += 1
        href = attr_map.get("href")
        if tag == "a" and href:
            self.links.append(href)


def _nav_paths(items: list[dict[str, object]]) -> list[str]:
    paths: list[str] = []
    for item in items:
        for value in item.values():
            if isinstance(value, str):
                paths.append(value)
            elif isinstance(value, list):
                paths.extend(_nav_paths(value))
    return paths


def check(site: Path, base_path: str = "/") -> list[str]:
    """Validate built site directory and return a list of error strings."""

    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "mkdocs.yml").read_text(encoding="utf-8"))
    sources = {
        p.relative_to(root / "docs").as_posix()
        for p in (root / "docs").rglob("*.md")
    }
    nav = _nav_paths(config["nav"])
    errors: list[str] = []

    if set(nav) != sources or len(nav) != len(set(nav)):
        missing = sorted(sources - set(nav))
        extra = sorted(set(nav) - sources)
        duplicates = len(nav) - len(set(nav))
        errors.append(
            f"Navigation mismatch: missing={missing}, extra={extra}, "
            f"duplicates={duplicates}"
        )

    pages = {
        p.resolve(): Page(p.read_text(encoding="utf-8"))
        for p in site.rglob("*.html")
    }
    if not pages:
        return [*errors, "No built HTML pages found"]

    for path, page in sorted(pages.items()):
        rel = path.relative_to(site)
        if page.h1 != 1:
            errors.append(f"{rel}: expected one H1, found {page.h1}")
        for href in page.links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            local_path = unquote(url.path)
            if local_path.startswith(base_path) and base_path != "/":
                local_path = "/" + local_path[len(base_path) :]
            if url.path:
                target = (
                    site / local_path.lstrip("/")
                    if local_path.startswith("/")
                    else path.parent / local_path
                )
            else:
                target = path
            if target.is_dir():
                target = target / "index.html"
            target = target.resolve()
            if not target.exists():
                errors.append(f"{rel}: missing local link {href}")
            elif url.fragment and target in pages:
                fragment = unquote(url.fragment)
                if fragment not in pages[target].ids:
                    errors.append(f"{rel}: missing anchor {href}")

    for pdf_rel in REQUIRED_PDFS:
        pdf_path = site / pdf_rel
        if not pdf_path.is_file() or pdf_path.stat().st_size < 50_000:
            errors.append(f"Missing or truncated built PDF: {pdf_rel}")

    for page_name in MATH_PAGES:
        html_path = site / page_name / "index.html"
        if not html_path.is_file():
            errors.append(f"Missing expected math page: {page_name}")
            continue
        text = html_path.read_text(encoding="utf-8")
        if (
            'class="arithmatex"' not in text
            or "mathjax@3.2.2" not in text
            or "javascripts/mathjax.js" not in text
        ):
            errors.append(f"Missing math markup/assets: {page_name}")

    api_page = site / "api/python_api/index.html"
    if not api_page.is_file():
        errors.append("Missing generated Python API page: api/python_api/index.html")
    else:
        api_text = api_page.read_text(encoding="utf-8")
        if "doc-object" not in api_text:
            errors.append("Missing mkdocstrings doc-object markup in api/python_api")
        for sym in REQUIRED_API_SYMBOLS:
            if sym not in api_text:
                errors.append(f"Missing symbol {sym!r} in api/python_api/index.html")

    search_index = site / "search/search_index.json"
    if not search_index.is_file():
        errors.append("Missing search index: search/search_index.json")
    else:
        search = json.loads(search_index.read_text(encoding="utf-8"))
        locations = [entry["location"] for entry in search["docs"]]
        for name in sorted(sources):
            source = (root / "docs" / name).read_text(encoding="utf-8")
            if source.startswith("---"):
                parts = source.split("---", 2)
                if len(parts) == 3:
                    meta = yaml.safe_load(parts[1]) or {}
                    if meta.get("search", {}).get("exclude"):
                        prefix = name[:-3] + "/"
                        if any(loc.startswith(prefix) for loc in locations):
                            errors.append(f"Historical page still indexed: {name}")

    return errors


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    site = Path(args[0] if len(args) > 0 else "site").resolve()
    base_path = args[1] if len(args) > 1 else "/"
    if not (base_path.startswith("/") and base_path.endswith("/")):
        print("Base path must start and end with '/'", file=sys.stderr)
        return 2
    errors = check(site, base_path)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(
        "Documentation audit passed: navigation, H1 headings, local links/anchors, "
        "PDF manuals/projects, math assets, mkdocstrings API, and search exclusions."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
