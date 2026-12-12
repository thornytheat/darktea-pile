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
