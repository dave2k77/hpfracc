# Phase C Phantom-Brain Example

End-to-end experimental demonstration composing:

1. `hp.brain.random_modular` synthetic modular connectome
2. `hp.brain.FractionalWilsonCowan` E/I node dynamics
3. `hp.observe.LinearLeadField` synthetic EEG-like sensor projection
4. `hp.data.generate_synthetic_eeg` across subcritical, near-critical, and
   supercritical parameter regimes
5. `hp.metrics.criticality.report` returning separated point and interval
   estimates with explicit non-clinical provenance metadata.

Research software only — no biological, clinical, diagnostic, or
subject-specific claims.

```bash
uv run python examples/phantom_brain/phantom_eeg_criticality.py
```
