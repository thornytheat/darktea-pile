"""Public contracts for deterministic cross-shard fermentation gradient reduction."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any


@dataclass(frozen=True)
class MicroGradient:
    slice_id: str
    pile_id: str
    cellar_room: str
    turn_cycle: int
    rule_version: str
    valid_count: int
    ignored_count: int
    sum_grad: tuple[float, float, float, float, float]
    mean_grad: tuple[float, float, float, float, float]
    sum_squared_err: float
    sum_observed_theabrownin: float
    max_core_temp_c: float
    grad_l2_norm: float
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sum_grad"] = list(self.sum_grad)
        data["mean_grad"] = list(self.mean_grad)
        return data


@dataclass(frozen=True)
class ReducedPileGradient:
    pile_id: str
    cellar_room: str
    turn_cycle: int
    rule_version: str
    shard_count: int
    valid_count: int
    ignored_count: int
    sum_grad: tuple[float, float, float, float, float]
    mean_grad: tuple[float, float, float, float, float]
    mean_squared_err: float
    mean_observed_theabrownin: float
    max_core_temp_c: float
    grad_l2_norm: float
    reduction_digest: str

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["sum_grad"] = list(self.sum_grad)
        data["mean_grad"] = list(self.mean_grad)
        return data


@dataclass(frozen=True)
class ShardReduceReport:
    pile_gradients: tuple[ReducedPileGradient, ...]
    total_slices: int
    total_valid_samples: int
    total_ignored_samples: int

    def by_pile(self) -> dict[str, ReducedPileGradient]:
        return {g.pile_id: g for g in self.pile_gradients}


def compute_reduction_digest(
    pile_id: str,
    rule_version: str,
    valid_count: int,
    mean_grad: tuple[float, float, float, float, float],
    mean_observed: float,
) -> str:
    payload = {
        "pile_id": pile_id,
        "rule_version": rule_version,
        "valid_count": int(valid_count),
        "mean_grad": [round(float(v), 12) for v in mean_grad],
        "mean_observed": round(float(mean_observed), 12),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]
