"""Experimental synthetic EEG-like dataset generation and I/O namespace."""

from hpfracc.data import synthetic
from hpfracc.data.synthetic import (
    RegimeSpec,
    SyntheticEEGDataset,
    default_regime_specs,
    generate_synthetic_eeg,
    load_synthetic_dataset,
    save_synthetic_dataset,
)

__all__ = [
    "RegimeSpec",
    "SyntheticEEGDataset",
    "default_regime_specs",
    "generate_synthetic_eeg",
    "load_synthetic_dataset",
    "save_synthetic_dataset",
    "synthetic",
]
