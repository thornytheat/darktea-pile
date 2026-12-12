"""Pre/post batch reconciliation audit, 5-mode equivalence replay, and O(N) linear benchmark."""

from .contracts import (
    EquivalenceReplayReport,
    LinearBenchReport,
    ModeEquivalenceRow,
    ReconcileAuditSummary,
)
from .service import BrewProbeService

__all__ = [
    "BrewProbeService",
    "EquivalenceReplayReport",
    "LinearBenchReport",
    "ModeEquivalenceRow",
    "ReconcileAuditSummary",
]
