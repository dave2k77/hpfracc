# Documentation Maintenance

HPFRACC's documentation website is built with **MkDocs Material**, **MathJax
3.2.2**, and **mkdocstrings** and published automatically to GitHub Pages at
[drc-sciml-research-lab.github.io/hpfracc](https://drc-sciml-research-lab.github.io/hpfracc/). Read the Docs
configuration is also provided in `.readthedocs.yaml`.

## Local Build & Audit

From the repository root with the locked `dev` environment:

```bash
uv sync --locked --extra dev
uv run --frozen mkdocs serve
```

Run both strict builds and the built-site audit before pushing:

```bash
uv run --frozen mkdocs build --strict
uv run --frozen python scripts/check_docs.py site /
uv run --frozen mkdocs build --strict --config-file mkdocs.pages.yml
uv run --frozen python scripts/check_docs.py site /hpfracc/
```

`scripts/check_docs.py` checks:

1. exact navigation coverage in `mkdocs.yml` (no missing, extra, or duplicate
   Markdown files);
2. exactly one `<h1>` per built HTML page;
3. valid local links and `#fragment` anchors (resolving subpath `/hpfracc/`
   when auditing `mkdocs.pages.yml`);
4. presence of all seven compiled XeLaTeX PDFs under `guides/pdf/` and
   `projects/pdf/`;
5. MathJax/Arithmatex markup and assets on core mathematical pages;
6. `mkdocstrings` API documentation output on `api/python_api/index.html`;
7. absence of `search.exclude: true` historical plans/checkpoints from
   `site/search/search_index.json`.

Browser review is still required for layout, dark/light contrast, responsive
viewports, and live MathJax typesetting.

## Mathematical Notation

Use `$...$` for inline math and `$$` on separate lines for display equations:

```markdown
For a constant $f(t) = c$, $D_{\mathrm{RL}}^\alpha c = \frac{c t^{-\alpha}}{\Gamma(1-\alpha)}$.

$$
E_\alpha(z) = \sum_{k=0}^{\infty} \frac{z^k}{\Gamma(\alpha k + 1)}.
$$
```

`pymdownx.arithmatex` (`generic: true`) protects TeX wrappers during Markdown
conversion; `docs/javascripts/mathjax.js` configures MathJax 3.2.2 to typeset
them on page load. `navigation.instant` is intentionally disabled so every
page navigation triggers a clean MathJax initialization.

## Rebuilding XeLaTeX Manuals & Project PDFs

The standalone A4 PDFs are committed under `docs/guides/pdf/` and
`docs/projects/pdf/` and served directly by the website. To rebuild them
locally (requires XeLaTeX and Pygments):

```bash
uv run --frozen python scripts/build_manual_pdfs.py
uv run --frozen python scripts/build_project_pdfs.py
```

## Consistency Tests

Run the documentation consistency guards as part of pytest:

```bash
uv run --frozen python -m pytest \
  tests/unit/test_docs_consistency.py \
  tests/unit/test_development_status_docs.py \
  tests/unit/test_project_walkthroughs_docs.py \
  tests/unit/test_phase_d_benchmarks_docs.py
```

## Hosting & Subpath Changes

GitHub Pages deploys via `.github/workflows/pages.yml` on pushes to `main` and
manual `workflow_dispatch`. `.github/workflows/ci.yml` runs both strict builds
and `scripts/check_docs.py` on every push and pull request.

If the hosting URL or subpath changes, update `site_url` in `mkdocs.yml` and
`mkdocs.pages.yml`, `[project.urls]` in `pyproject.toml`, `url` in
`CITATION.cff`, `README.md`, and the subpath argument passed to
`scripts/check_docs.py` in both workflows.
