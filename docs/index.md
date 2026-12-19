---
hide:
  - navigation
  - toc
---

<div class="hp-home">
  <section class="hp-hero" aria-labelledby="hp-title">
    <div class="hp-hero-copy">
      <p class="hp-eyebrow">Open source · Python 3.11+ · JAX-native · Reproducible research</p>
      <h1 id="hp-title">Fractional calculus and dynamical systems, built for differentiable research.</h1>
      <p class="hp-lede">Evaluate Caputo, Riemann–Liouville, and Grünwald–Letnikov operators, solve fractional differential equations, and run SciML and Bayesian inference with provenance intact. <strong>HPFRACC</strong> prioritizes numerical correctness, stability, and differentiability on CPU and single accelerators.</p>
      <div class="hp-actions">
        <a class="md-button md-button--primary" href="quickstart/">Get started</a>
        <a class="md-button" href="api/reference/">Explore the API</a>
      </div>
      <p class="hp-hero-meta">v0.1.0.post1 · <a href="https://pypi.org/project/hpfracc/">PyPI</a> · <a href="https://doi.org/10.5281/zenodo.25028960">DOI 10.5281/zenodo.25028960</a> · <a href="guides/">User Manuals (PDF)</a> · <a href="https://github.com/drc-sciml-research-lab/hpfracc">GitHub</a></p>
    </div>
    <div class="hp-hero-visual" aria-label="Mittag-Leffler fractional relaxation curves compared with exponential decay and three-layer HPFRACC architecture">
      <div class="hp-visual-head"><span class="hp-status-dot"></span><span>Mittag-Leffler relaxation <em>E</em><sub>&alpha;</sub>(&minus;<em>t</em><sup>&alpha;</sup>)</span></div>
      <svg class="hp-trace" viewBox="0 0 520 156" role="img" aria-label="Exact Mittag-Leffler decay curves for alpha equal to 0.45, 0.75, and 1.0 over t from 0 to 4">
        <defs>
          <linearGradient id="hp-fill-045" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0" stop-color="#53d3bc" stop-opacity="0.22"/>
            <stop offset="1" stop-color="#53d3bc" stop-opacity="0"/>
          </linearGradient>
        </defs>
        <path class="hp-grid-line" d="M32 16H500M32 75H500M32 134H500"/>
        <text class="hp-axis-label" x="8" y="20">1.0</text>
        <text class="hp-axis-label" x="8" y="79">0.5</text>
        <text class="hp-axis-label" x="14" y="138">0</text>
        <text class="hp-axis-label" x="30" y="151">0</text>
        <text class="hp-axis-label" x="262" y="151">2</text>
        <text class="hp-axis-label" x="492" y="151">4</text>
        <path fill="url(#hp-fill-045)" d="M32.0 16.0 L41.8 49.2 L51.5 57.6 L61.2 63.0 L71.0 67.0 L80.8 70.1 L90.5 72.7 L100.2 74.9 L110.0 76.9 L119.8 78.6 L129.5 80.1 L139.2 81.4 L149.0 82.7 L158.8 83.8 L168.5 84.9 L178.2 85.8 L188.0 86.8 L197.8 87.6 L207.5 88.4 L217.2 89.1 L227.0 89.8 L236.8 90.5 L246.5 91.1 L256.2 91.7 L266.0 92.3 L275.8 92.8 L285.5 93.3 L295.2 93.8 L305.0 94.3 L314.8 94.8 L324.5 95.2 L334.2 95.6 L344.0 96.0 L353.8 96.4 L363.5 96.8 L373.2 97.2 L383.0 97.5 L392.8 97.9 L402.5 98.2 L412.2 98.5 L422.0 98.8 L431.8 99.1 L441.5 99.4 L451.2 99.7 L461.0 100.0 L470.8 100.2 L480.5 100.5 L490.2 100.7 L500.0 101.0 V134 H32 Z"/>
        <path class="hp-curve-exp" d="M32.0 16.0 L41.8 25.4 L51.5 34.1 L61.2 42.1 L71.0 49.4 L80.8 56.2 L90.5 62.4 L100.2 68.2 L110.0 73.4 L119.8 78.3 L129.5 82.7 L139.2 86.8 L149.0 90.6 L158.8 94.1 L168.5 97.3 L178.2 100.2 L188.0 102.9 L197.8 105.4 L207.5 107.7 L217.2 109.8 L227.0 111.7 L236.8 113.5 L246.5 115.1 L256.2 116.6 L266.0 118.0 L275.8 119.3 L285.5 120.5 L295.2 121.6 L305.0 122.6 L314.8 123.5 L324.5 124.3 L334.2 125.1 L344.0 125.8 L353.8 126.5 L363.5 127.1 L373.2 127.6 L383.0 128.1 L392.8 128.6 L402.5 129.0 L412.2 129.4 L422.0 129.8 L431.8 130.1 L441.5 130.4 L451.2 130.7 L461.0 131.0 L470.8 131.2 L480.5 131.4 L490.2 131.7 L500.0 131.8"/>
        <path class="hp-curve-075" d="M32.0 16.0 L41.8 33.9 L51.5 44.2 L61.2 52.1 L71.0 58.5 L80.8 64.0 L90.5 68.7 L100.2 72.8 L110.0 76.4 L119.8 79.7 L129.5 82.6 L139.2 85.2 L149.0 87.6 L158.8 89.8 L168.5 91.8 L178.2 93.6 L188.0 95.3 L197.8 96.9 L207.5 98.4 L217.2 99.7 L227.0 101.0 L236.8 102.1 L246.5 103.2 L256.2 104.3 L266.0 105.2 L275.8 106.2 L285.5 107.0 L295.2 107.8 L305.0 108.6 L314.8 109.3 L324.5 110.0 L334.2 110.6 L344.0 111.3 L353.8 111.8 L363.5 112.4 L373.2 112.9 L383.0 113.4 L392.8 113.9 L402.5 114.4 L412.2 114.8 L422.0 115.3 L431.8 115.7 L441.5 116.0 L451.2 116.4 L461.0 116.8 L470.8 117.1 L480.5 117.4 L490.2 117.8 L500.0 118.1"/>
        <path class="hp-curve-045" d="M32.0 16.0 L41.8 49.2 L51.5 57.6 L61.2 63.0 L71.0 67.0 L80.8 70.1 L90.5 72.7 L100.2 74.9 L110.0 76.9 L119.8 78.6 L129.5 80.1 L139.2 81.4 L149.0 82.7 L158.8 83.8 L168.5 84.9 L178.2 85.8 L188.0 86.8 L197.8 87.6 L207.5 88.4 L217.2 89.1 L227.0 89.8 L236.8 90.5 L246.5 91.1 L256.2 91.7 L266.0 92.3 L275.8 92.8 L285.5 93.3 L295.2 93.8 L305.0 94.3 L314.8 94.8 L324.5 95.2 L334.2 95.6 L344.0 96.0 L353.8 96.4 L363.5 96.8 L373.2 97.2 L383.0 97.5 L392.8 97.9 L402.5 98.2 L412.2 98.5 L422.0 98.8 L431.8 99.1 L441.5 99.4 L451.2 99.7 L461.0 100.0 L470.8 100.2 L480.5 100.5 L490.2 100.7 L500.0 101.0"/>
      </svg>
      <div class="hp-legend" aria-hidden="true">
        <span><i class="hp-swatch hp-swatch--045"></i>α = 0.45</span>
        <span><i class="hp-swatch hp-swatch--075"></i>α = 0.75</span>
        <span><i class="hp-swatch hp-swatch--100"></i>α = 1.0 (exp)</span>
      </div>
      <div class="hp-flow">
        <div><span>01</span><strong>Operators &amp; Solvers</strong><small>Caputo, RL, GL · explicit, implicit, graded, adaptive</small></div>
        <div><span>02</span><strong>Differentiable SciML &amp; UQ</strong><small>NeuralFODE/FSDE, PINNs, VI, HMC, SBC, Volterra–Lévy</small></div>
        <div><span>03</span><strong>Audited &amp; Reproducible</strong><small>Provenance, SHA-256 manifests, CPU/GPU checks</small></div>
      </div>
    </div>
  </section>

  <section class="hp-section" aria-labelledby="layers">
    <div class="hp-section-heading">
      <p class="hp-eyebrow">One library · Three layers</p>
      <h2 id="layers">Choose the layer your research needs</h2>
      <p>Full-history references stay default; accelerated approximations, SciML wrappers, and domain prototypes remain explicit and tagged by stability tier.</p>
    </div>
    <div class="hp-mode-grid">
      <article class="hp-mode-card">
        <div class="hp-mode-number">01 / NUMERICAL CORE</div>
        <h3>Fractional Operators &amp; Solvers</h3>
        <p>Uniform and graded-mesh Caputo, Riemann–Liouville, and Grünwald–Letnikov operators paired with PECE, implicit, and adaptive solvers.</p>
        <div class="hp-mode-detail">Full · FFT · Short-memory · SOE · PECE</div>
        <a href="tutorials/fractional_operators_and_solvers/">Explore operators &amp; solvers <span aria-hidden="true">→</span></a>
      </article>
      <article class="hp-mode-card">
        <div class="hp-mode-number">02 / SCIML &amp; BAYESIAN UQ</div>
        <h3>Differentiable Models &amp; Inference</h3>
        <p>Train solver-backed NeuralFODE/FSDE models and Caputo PINNs, run pure-JAX VI/HMC/SBC, and explore controlled Volterra–Lévy FSDEs.</p>
        <div class="hp-mode-detail">NeuralFODE · PINNs · VI · HMC · Volterra–Lévy</div>
        <a href="tutorials/sciml_and_bayesian_inference/">Explore SciML &amp; inference <span aria-hidden="true">→</span></a>
      </article>
      <article class="hp-mode-card">
        <div class="hp-mode-number">03 / RESEARCH ECOSYSTEM</div>
        <h3>Manuals, Projects &amp; Phantom Brain</h3>
        <p>Study XeLaTeX handbooks and five thesis-grade projects, evaluate synthetic criticality diagnostics, and lock runs with SHA-256 manifests.</p>
        <div class="hp-mode-detail">2 XeLaTeX PDFs · 5 projects · Criticality · CLI</div>
        <a href="guides/">Browse manuals &amp; projects <span aria-hidden="true">→</span></a>
      </article>
    </div>
  </section>

  <section class="hp-start" aria-labelledby="start">
    <div>
      <p class="hp-eyebrow">First run</p>
      <h2 id="start">From install to a Caputo simulation</h2>
      <p>The core package requires only <code>jax&gt;=0.4.30</code> at runtime. Inspect your hardware provenance from the CLI, then evaluate a full-history Caputo derivative or integrate a fractional ODE.</p>
      <p><a href="quickstart/">Follow the full quickstart →</a> · <a href="installation/">Installation options →</a></p>
    </div>
    <div class="hp-command" aria-label="Quickstart commands and Python example">
      <div class="hp-command-top"><span></span><span></span><span></span><small>terminal &amp; python</small></div>
      <pre><code>pip install hpfracc
hpfracc info

# Python: full-history Caputo derivative &amp; FDE simulation
import jax.numpy as jnp, hpfracc as hp
ts = jnp.arange(101) * 0.01
dx = hp.ops.caputo(ts**2, dt=0.01, order=0.5)
f = lambda t, y, p, *, rng_key=None, inputs=None: p * y
sol = hp.solvers.simulate(
    model=f, ts=ts, solver=hp.solvers.PredictorCorrector(dt=0.01, order=0.7),
    initial_state=jnp.asarray(1.0), params=jnp.asarray(-0.8),
)</code></pre>
    </div>
  </section>

  <section class="hp-section hp-paths" aria-labelledby="paths">
    <div class="hp-section-heading">
      <p class="hp-eyebrow">Find your route</p>
      <h2 id="paths">Go deeper</h2>
    </div>
    <div class="hp-path-grid">
      <a href="guides/"><strong>User Manuals (LaTeX &amp; PDF)</strong><span>Biomedical Researcher and Computational Scientist handbooks built via XeLaTeX.</span></a>
      <a href="projects/"><strong>5 Research Project Walkthroughs</strong><span>Portfolio- and thesis-grade PDFs paired with runnable pure-JAX reference scripts.</span></a>
      <a href="validation/capabilities/"><strong>Validation &amp; Capability Matrix</strong><span>Supported combinations, convergence audits, CPU/GPU crossovers, and release bundles.</span></a>
      <a href="api/python_api/"><strong>Python API Reference</strong><span>Stability tiers, engineering contracts, and docstring-generated module documentation.</span></a>
    </div>
  </section>

</div>

<div class="hp-home hp-home--tail" markdown="1">

<div class="hp-status-strip" markdown="1">
Active phase: Phase D

Latest tagged release: `0.1.0.post1` (2026-12-10).

Research release `0.1.0` graduates from pre-alpha and ships Phases A–D ([v0.1.0 Report Bundle](validation/reports/v0.1.0/README.md), [v0.1.0a2 Report Bundle](validation/reports/v0.1.0a2/README.md)). See the [roadmap](developer/roadmap.md#current-development-state) for released capabilities, post-v0.1 `v0.2.0`/`v0.3.0` tracks (including unreleased `v0.2.0` Milestone 1 APIs on `main`), and open gates. Review [validation status](validation/status.md) for case-specific evidence and the [API contract](api/contract.md) for stability tiers.
</div>

</div>

<div class="hp-home">
  <aside class="hp-scope">
    <strong>Research software only.</strong> HPFRACC is not clinical, diagnostic, or subject-specific decision software. Neural mass, neural field, EEG, criticality, and phantom-brain modules are strictly experimental prototypes and model-relative research artifacts under <a href="developer/domain-model-guardrails/">Domain Model Guardrails</a>. <a href="research_usage/">Read the research usage policy →</a>
  </aside>
  <p class="hp-footer-note">Using HPFRACC in published research? <a href="citation/">Cite the software</a> (Concept DOI <code>10.5281/zenodo.25028960</code>) and inspect the <a href="changelog/">changelog</a> when comparing across releases.</p>
</div>
