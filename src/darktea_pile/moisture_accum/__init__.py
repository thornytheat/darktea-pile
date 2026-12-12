"""Microbatch gradient accumulation, L2 norm clipping, and turn-cycle decay scheduling."""

from .contracts import (
    AccumStepResult,
    AccumulationSchedule,
    PileUpdateReceipt,
    PileWeightState,
)
from .service import MoistureAccumService

__all__ = [
    "AccumStepResult",
    "AccumulationSchedule",
    "MoistureAccumService",
    "PileUpdateReceipt",
    "PileWeightState",
]
