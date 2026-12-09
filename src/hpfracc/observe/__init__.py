"""Experimental forward observation-model namespace."""

from hpfracc.observe import eeg
from hpfracc.observe.eeg import LinearLeadField
from hpfracc.observe.runner import ObservationResult, run

__all__ = [
    "LinearLeadField",
    "ObservationResult",
    "eeg",
    "run",
]
