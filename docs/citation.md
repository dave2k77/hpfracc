# Citation Guidance

If you use HPFRACC in published research, cite the software archive and report
runtime provenance so other researchers can reproduce your numerical results.

## Software Citation

The authoritative citation record is `CITATION.cff` at the repository root.
Prefer the Zenodo **Concept DOI** `10.5281/zenodo.25028960`, which resolves to
the latest archived release, or cite a specific archived version DOI (for
example `10.5281/zenodo.25028961` for `v0.1.0`).

- **Title:** HPFRACC: High-Performance Fractional Calculus for Differentiable
  Scientific Computing
- **Author:** Davian Ricardo Chin (ORCID:
  `https://orcid.org/0009-0003-9434-3919`)
- **Affiliation:** University of Reading, School of Biological Sciences,
  Biomedical Engineering Division, Brain Embodiment Lab (BEL)
- **Version:** `0.1.0.post1` (2026-12-10)
- **Concept DOI:** `10.5281/zenodo.25028960`
- **Website:** `https://drc-sciml-research-lab.github.io/hpfracc/`
- **Repository:** `https://github.com/drc-sciml-research-lab/hpfracc`
- **License:** MIT

### BibTeX

```bibtex
@software{chin_hpfracc,
  author       = {Chin, Davian Ricardo},
  title        = {{HPFRACC}: High-Performance Fractional Calculus for Differentiable Scientific Computing},
  version      = {0.1.0.post1},
  year         = {2026},
  doi          = {10.5281/zenodo.25028960},
  url          = {https://doi.org/10.5281/zenodo.25028960},
  license      = {MIT}
}
```

## Provenance Fields to Report

In addition to citing the package, record:

- `hpfracc` version (`hp.__version__`) and git commit hash (or release tag);
- `hp.config.current_provenance().to_dict()` (JAX version, backend, device,
  `jax_enable_x64`, Python/OS);
- operator/solver configuration (`history`, `weight_evaluation`, `soe_fit`,
  `soe_scan`, grid spacing or nodes, fractional order);
- explicit `PRNGKey` seeds and `ExperimentManifest` SHA-256 verification status.

See [CLI & Reproducibility](cli_and_reproducibility.md) and
[Research Usage Policy](research_usage.md).

## Key Methodological References

When describing the underlying discretizations and inference diagnostics, cite
the primary literature alongside HPFRACC:

- Diethelm, K., Ford, N. J., & Freed, A. D. (2002). A predictor-corrector
  approach for the numerical solution of fractional differential equations.
  *Nonlinear Dynamics*, 29, 3–22.
- Sun, X., & Wu, X. (2006). Fully discrete finite difference schemes for
  fractional diffusion equations (L1 Caputo discretization).
- Stynes, M., O'Riordan, E., & Gracia, J. L. (2017). Error analysis of a finite
  difference method on graded meshes for a time-fractional diffusion equation.
  *SIAM Journal on Numerical Analysis*, 55(2), 1057–1079.
- Chambers, J. M., Mallows, C. L., & Stuck, B. W. (1976). A method for
  simulating stable random variables. *JASA*, 71(354), 340–344.
- Talts, S., Betancourt, M., Simpson, D., Vehtari, A., & Gelman, A. (2018).
  Validating Bayesian inference algorithms with simulation-based calibration.
- Wilson, H. R., & Cowan, J. D. (1972). Excitatory and inhibitory interactions
  in localized populations of model neurons. *Biophysical Journal*, 12(1), 1–24.
- Matignon, D. (1996). Stability results for fractional differential equations
  with applications to control processing. *CESA*, 2, 963–968.
