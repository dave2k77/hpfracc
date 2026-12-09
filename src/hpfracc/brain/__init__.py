"""Experimental neural mass, neural field, and brain-model namespace."""

from hpfracc.brain import connectomes, node_models, phantom
from hpfracc.brain._guardrails import NON_CLINICAL_DISCLAIMER
from hpfracc.brain.connectomes import Connectome, random_modular
from hpfracc.brain.node_models import FractionalWilsonCowan
from hpfracc.brain.phantom import PhantomBrain, PhantomSimulationResult

__all__ = [
    "Connectome",
    "FractionalWilsonCowan",
    "NON_CLINICAL_DISCLAIMER",
    "PhantomBrain",
    "PhantomSimulationResult",
    "connectomes",
    "node_models",
    "phantom",
    "random_modular",
]
