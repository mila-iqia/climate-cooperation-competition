"""JAX Large Population Models (AgentTorch-in-JAX) for firm-level climate dynamics."""

from .core import PopulationRunner, Substep, aggregate_to_groups, sparse_message_pass
from .firms import (
    FirmLobbyingSubstep,
    FirmPopulation,
    FirmProductionSubstep,
    PublicSentimentSubstep,
    disaggregate_mrio_to_firms,
    load_emrio_sparse,
)

__all__ = [
    "Substep",
    "PopulationRunner",
    "aggregate_to_groups",
    "sparse_message_pass",
    "FirmPopulation",
    "FirmProductionSubstep",
    "FirmLobbyingSubstep",
    "PublicSentimentSubstep",
    "disaggregate_mrio_to_firms",
    "load_emrio_sparse",
]
