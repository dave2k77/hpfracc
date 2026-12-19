# Installation

HPFRACC requires **Python 3.11 or later**. The core package declares only a
single runtime dependency: `jax>=0.4.30`. Validation tools (`scipy`, `mpmath`,
`hypothesis`, `pytest`) and documentation tools (`mkdocs`, `mkdocs-material`,
`mkdocstrings`) remain optional extras so the core runtime stays lightweight.

## Released Package (PyPI)

Install the CPU-ready core package from PyPI and check your runtime provenance:

```bash
pip install hpfracc
hpfracc info
```

On Linux x86-64 systems with an NVIDIA CUDA 13 driver installed, add the `cuda13`
extra:

```bash
pip install "hpfracc[cuda13]"
JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false hpfracc info
```

`hpfracc[cuda13]` installs JAX's GPU library wheels; it does not install an
NVIDIA driver. Setting `JAX_PLATFORMS=cuda,cpu` requires CUDA while keeping a
CPU backend available for JAX debug callbacks.

## Optional Extras

| Extra | Dependencies | Purpose |
| --- | --- | --- |
| *(core)* | `jax>=0.4.30` | Operators, solvers, SciML, VI/HMC, Volterra FSDEs, SVG viz, CLI |
| `cuda13` | `jax[cuda13]>=0.4.30` (Linux x86-64) | NVIDIA CUDA 13 accelerator wheels |
| `test` | `hypothesis`, `mpmath`, `pytest`, `scipy` | Unit, property, convergence, and validation benchmarks |
| `docs` | `mkdocs>=1.6,<2.0`, `mkdocs-material>=9.5`, `mkdocstrings[python]>=0.26` | Local documentation build, MathJax, and docstring API reference |
| `dev` | `test` + `docs` + `ruff>=0.16.7` | Full reproducible contributor environment |

## Optional Runtime Integrations (Unbundled)

HPFRACC interoperates with three optional packages via lazy imports or duck
typing without adding them as hard dependencies:

- **`blackjax`**: Required only when calling `hp.prob.sample_blackjax_nuts`.
  Install separately with `pip install blackjax` or use built-in
  `hp.prob.sample_hmc` / `hp.prob.fit_vi`.
- **`optax`**: Any `(init, update)` transformation can be passed to
  `hp.train.as_optimizer`. Pure-JAX `hp.train.sgd` and `hp.train.adam` need no
  extra install.
- **`matplotlib`**: Optional `ax=` delegation in `hp.viz` plotting functions.
  Default SVG rendering uses pure Python standard library only.

## Source Checkout (`uv` Locked Environment)

Contributors and researchers reproducing validation bundles should use the
committed `uv.lock` file:

```bash
git clone https://github.com/drc-sciml-research-lab/hpfracc.git
cd hpfracc
uv sync --locked --extra dev
uv run --frozen hpfracc info
```

For an optional CUDA 13 development environment on Linux x86-64 without
overwriting the CPU `.venv`, isolate it with `UV_PROJECT_ENVIRONMENT`:

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.local/share/hpfracc/venv-cuda13"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
uv sync --locked --extra dev --extra cuda13 --python 3.13
JAX_PLATFORMS=cuda,cpu uv run --frozen --extra dev --extra cuda13 \
  python -c 'import jax; print(jax.devices())'
```

Unset `UV_PROJECT_ENVIRONMENT` to return to the default CPU environment.

## Building the Documentation Locally

```bash
uv run --frozen mkdocs serve
```

Or perform strict static builds matching CI and GitHub Pages:

```bash
uv run --frozen mkdocs build --strict
uv run --frozen python scripts/check_docs.py site /
uv run --frozen mkdocs build --strict --config-file mkdocs.pages.yml
uv run --frozen python scripts/check_docs.py site /hpfracc/
```

See [Documentation Maintenance](documentation.md) for MathJax, `mkdocstrings`,
and XeLaTeX PDF manual build instructions.
