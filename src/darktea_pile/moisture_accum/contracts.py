"""Public contracts for dark tea pile microbatch gradient accumulation and update scheduling."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from darktea_pile.cellar_store.contracts import PileCheckpoint, RuleVersionRecord


@dataclass(frozen=True)
class AccumulationSchedule:
    rule_version: str
    base_lr: float = 0.08
    decay_rate: float = 0.12
    grad_clip_norm: float = 1.5
    min_lr: float = 0.005

    @classmethod
    def from_rule(cls, rule: RuleVersionRecord) -> AccumulationSchedule:
        return cls(
            rule_version=rule.rule_version,
            base_lr=rule.base_lr,
            decay_rate=rule.decay_rate,
            grad_clip_norm=rule.grad_clip_norm,
        )


@dataclass(frozen=True)
class PileWeightState:
    pile_id: str
    cellar_room: str
    rule_version: str
    weights: tuple[float, float, float, float, float]
    theabrownin_idx: float
    step_count: int
    total_valid_samples: int

    @classmethod
    def from_checkpoint(cls, cp: PileCheckpoint) -> PileWeightState:
        return cls(
            pile_id=cp.pile_id,
            cellar_room=cp.cellar_room,
            rule_version=cp.rule_version,
            weights=cp.weights_tuple(),
            theabrownin_idx=cp.theabrownin_idx,
            step_count=cp.step_count,
            total_valid_samples=cp.total_valid_samples,
        )


@dataclass(frozen=True)
class AccumStepResult:
    pile_id: str
    rule_version: str
    turn_cycle: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    clipped_grad: tuple[float, float, float, float, float]
    delta_weights: tuple[float, float, float, float, float]
    new_weights: tuple[float, float, float, float, float]
    delta_theabrownin: float
    new_theabrownin_idx: float

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["clipped_grad"] = list(self.clipped_grad)
        data["delta_weights"] = list(self.delta_weights)
        data["new_weights"] = list(self.new_weights)
        return data


@dataclass(frozen=True)
class PileUpdateReceipt:
    batch_id: str
    pile_id: str
    rule_version: str
    status: str
    idempotent_replay: bool
    checkpoint: PileCheckpoint
    step_result: AccumStepResult | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "pile_id": self.pile_id,
            "rule_version": self.rule_version,
            "status": self.status,
            "idempotent_replay": self.idempotent_replay,
            "checkpoint": self.checkpoint.to_dict(),
            "step_result": self.step_result.to_dict() if self.step_result else None,
        }
