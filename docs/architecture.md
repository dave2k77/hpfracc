# Architecture

HPFRACC follows a **core-first, flat-namespace, JAX-native** architecture
governed by the v0.1 priority order:

1. Numerical correctness
2. Numerical stability
3. Differentiability
4. Reproducibility and provenance
5. Performance on CPU and single accelerator

## Package Layout (`src/hpfracc/`)

| Namespace | Role | Stability Tier |
| --- | --- | --- |
| `hp.ops` | Caputo, Riemann–Liouville, and Grünwald–Letnikov operators (`full`, `fft`, `short_memory`, `soe`, nonuniform `t=`) and SOE pole selection | `Provisional` |
| `hp.solvers` | Uniform explicit/implicit (`direct`/`stable` weights), nonuniform, adaptive, and experimental bounded-forcing Caputo solvers | `Provisional` / `Experimental` |
| `hp.config` | `Provenance`, `RuntimeTarget`, `ExperimentConfig`, `ExperimentManifest`, `run_experiment`, `verify_manifest` | `Provisional` |
| `hp.cli` | Non-JAX-eager CLI (`info`, `run-experiment`, `verify-manifest`, `validate`) | `Provisional` |
| `hp.typing` | Shared protocols and type aliases (`ArrayLike`, `PyTree`, `PRNGKey`, `DynamicsFn`) | `Provisional` |
| `hp.nn` | `NeuralFODE`, `NeuralFSDE`, Caputo PINN residuals, `GraphCoupledDynamics` | `Experimental` |
| `hp.train` | Pure-JAX `Trainer`, `sgd`/`adam`, Optax duck-typing, callbacks, pickle-free `.npz` checkpoints | `Experimental` |
| `hp.prob` | Stochastic FSDEs, scalar-grid calibration, VI, HMC, PPC, SBC, plus v0.2.0 M1 Volterra–Lévy FSDEs, SOE resolvent, and lazy BlackJAX adapter | `Experimental` |
| `hp.brain` | Synthetic block-modular `Connectome`, `FractionalWilsonCowan`, `PhantomBrain`, `NON_CLINICAL_DISCLAIMER` | `Experimental` |
| `hp.observe` | `LinearLeadField`, `run`, plus v0.2.0 M1 `TwoStageSynapticFilter` and `AffineObservationMap` | `Experimental` |
| `hp.metrics` | Trajectory, Welch PSD, uncertainty, and criticality diagnostics (`criticality.report`) | `Experimental` |
| `hp.data` | Synthetic multi-regime EEG-like dataset generator and `.npz` persistence | `Experimental` |
| `hp.viz` | Pure-Python deterministic SVG plotting helpers with optional Matplotlib hooks | `Experimental` |
| `hp.experimental` | Staging area for pre-contract sketches | `Experimental` |

Private implementation helpers live in underscored modules (e.g.,
`hpfracc._backend`, `hpfracc.solvers._uniform`, `hpfracc.solvers._nonuniform`,
`hpfracc.solvers._adaptive`, `hpfracc.solvers._weights`,
`hpfracc.ops._soe`, `hpfracc.ops._quadrature`, `hpfracc.viz._svg`) with no
stability guarantee.

## Key Architectural Invariants

1. **Lazy JAX imports (`_backend.py`)**: Importing `hpfracc`, constructing
   metadata dataclasses (`Provenance`, `ExperimentConfig`), parsing CLI flags
   (`hp.cli.build_parser`), or rendering SVG plots (`hp.viz`) never imports JAX
   eagerly.
2. **Single runtime dependency**: Only `jax>=0.4.30` is declared in
   `[project.dependencies]`. No NumPyro, Optax, SciPy, Matplotlib, or BlackJAX
   is required at runtime.
3. **Explicit history & approximation policies**: Full-history references remain
   defaults (`ADR 0002`); FFT, short-memory, and SOE approximations are always
   explicit opt-ins recorded in `OperatorInfo`.
4. **Structured frozen result dataclasses**: Functions return typed containers
   (`OperatorResult`, `SimulationResult`, `VIResult`, `MCMCResult`,
   `CriticalityReport`, `ObservationResult`, `PlotArtifact`) with JSON
   `to_dict()` exports and attached `Provenance` rather than loose tuples.
5. **Explicit PRNG keys & no hidden mutation**: All stochastic routines take an
   explicit JAX `PRNGKey` and avoid global mutable state.
6. **Non-clinical separation**: Domain modules (`hp.brain`, `hp.observe`,
   `hp.metrics`, `hp.data`, `hp.viz`) sit strictly above the numerical core and
   attach `hp.brain.NON_CLINICAL_DISCLAIMER`.

## Architecture Decision Records

- [ADR 0001: JAX-Only v0.1 Backend](developer/adr-0001-jax-only-v0.1.md)
- [ADR 0002: Full-History First](developer/adr-0002-full-history-first.md)
- [ADR 0003: Multi-Device Sharding Design](developer/adr-0003-multi-device-sharding.md)
