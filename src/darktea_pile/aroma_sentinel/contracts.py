"""Public contracts for fermentation drift gating, burn-pile quarantine, and rollback isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BurnGuardPolicy:
    warn_temp_c: float = 64.0
    burn_temp_c: float = 68.0
    severe_grad_norm: float = 6.0
    downweight_factor: float = 0.25
    max_weight_drift_l2: float = 0.35
    max_theabrownin_jump: float = 0.15
    # When True (default), BLOCK drift verdicts hold the batch in PENDING_REVIEW
    # instead of mutating the pile checkpoint, until a late reading corroborates them.
    drift_gate_enabled: bool = True
    # Minimum core-temperature acceleration (deg C per second) a late independent
    # reading must show over the held batch to corroborate the jump as a real trend.
    corroborate_min_warming_rate: float = 0.0


@dataclass(frozen=True)
class QuarantineDecision:
    slice_id: str
    pile_id: str
    rule_version: str
    action: str
    weight_factor: float
    severity: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DriftVerdict:
    pile_id: str
    batch_id: str
    status: str
    weight_drift_l2: float
    theabrownin_jump: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionReceipt:
    retraction_id: str
    batch_id: str
    pile_id: str
    new_revision: int
    reversed_delta: tuple[float, float, float, float, float]
    reversed_theabrownin: float
    restored_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["reversed_delta"] = list(self.reversed_delta)
        return data


@dataclass(frozen=True)
class RollbackIsolationReport:
    target_version: str
    rolled_back_versions: tuple[str, ...]
    restored_piles: tuple[str, ...]
    isolated_dirty_slices: int
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["rolled_back_versions"] = list(self.rolled_back_versions)
        data["restored_piles"] = list(self.restored_piles)
        return data


@dataclass(frozen=True)
class CorrectedTurn:
    """One already-committed turn-cycle result that was re-applied after a held jump was confirmed."""

    batch_id: str
    turn_cycle: int
    revision_before: int
    revision_after: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CorroborationReport:
    """Result of a late independent reading adjudicating a PENDING_REVIEW drift jump."""

    batch_id: str
    pile_id: str
    rule_version: str
    confirmed: bool
    pending_turn_cycle: int
    late_warming_rate_c_per_s: float
    held_warming_rate_c_per_s: float
    promoted: bool
    corrected_turns: tuple[CorrectedTurn, ...]
    checkpoint_revision: int
    state_digest: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["corrected_turns"] = [c.to_dict() for c in self.corrected_turns]
        return data
