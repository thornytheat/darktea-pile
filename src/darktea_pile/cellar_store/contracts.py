"""Public data contracts and errors for the fermentation cellar persistence layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any


class CellarStoreError(Exception):
    """Base error raised by the cellar persistence store."""


class OptimisticLockError(CellarStoreError):
    """Raised when a pile checkpoint revision does not match expected_revision."""


class IdempotencyConflictError(CellarStoreError):
    """Raised when an existing batch_id is replayed with a mismatched payload hash."""


class VersionMismatchError(CellarStoreError):
    """Raised when a batch references an inactive or rolled-back rule version."""


@dataclass(frozen=True)
class RuleVersionRecord:
    rule_version: str
    status: str
    temp_baseline_c: float = 55.0
    moisture_baseline: float = 0.28
    polyphenol_baseline: float = 0.16
    microbial_cap: float = 1_000_000.0
    variance_floor: float = 1e-10
    grad_clip_norm: float = 1.5
    base_lr: float = 0.08
    decay_rate: float = 0.12
    created_at_s: float = 0.0
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PileCheckpoint:
    pile_id: str
    cellar_room: str
    rule_version: str
    revision: int
    step_count: int
    turn_cycle: int
    total_valid_samples: int
    temp_coeff: float
    moisture_coeff: float
    polyphenol_coeff: float
    microbial_coeff: float
    bias: float
    theabrownin_idx: float
    state_digest: str
    updated_at_s: float = 0.0

    def weights_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.temp_coeff, self.moisture_coeff, self.polyphenol_coeff, self.microbial_coeff, self.bias)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchLedgerEntry:
    batch_id: str
    pile_id: str
    cellar_room: str
    rule_version: str
    turn_cycle: int
    payload_hash: str
    status: str
    valid_count: int
    delta_weights: tuple[float, float, float, float, float]
    delta_theabrownin: float
    checkpoint_revision: int
    retractable: bool = True
    created_at_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "delta_weights": list(self.delta_weights)}


@dataclass(frozen=True)
class QuarantineShardRecord:
    quarantine_id: str
    batch_id: str
    pile_id: str
    shard_id: str
    rule_version: str
    reason: str
    severity: float
    weight_factor: float
    created_at_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionRecord:
    retraction_id: str
    batch_id: str
    pile_id: str
    reason: str
    reversed_delta: tuple[float, float, float, float, float]
    reversed_theabrownin: float
    applied_revision: int
    created_at_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "reversed_delta": list(self.reversed_delta)}


# Batch ledger lifecycle states.
BATCH_STATUS_COMMITTED = "COMMITTED"
BATCH_STATUS_PENDING_REVIEW = "PENDING_REVIEW"
BATCH_STATUS_RETRACTED = "RETRACTED"
BATCH_STATUS_CORROBORATED = "CORROBORATED"


@dataclass(frozen=True)
class DriftGateRecord:
    """Persisted drift verdict so concurrent retries read the original adjudication."""

    batch_id: str
    pile_id: str
    rule_version: str
    turn_cycle: int
    status: str
    weight_drift_l2: float
    theabrownin_jump: float
    max_core_temp_c: float
    reason: str
    payload_hash: str
    warming_rate_c_per_s: float = 0.0
    created_at_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_checkpoint_digest(
    pile_id: str, rule_version: str, weights: tuple[float, float, float, float, float],
    theabrownin_idx: float, total_valid_samples: int,
) -> str:
    payload = {
        "pile_id": pile_id, "rule_version": rule_version,
        "weights": [round(float(w), 12) for w in weights],
        "theabrownin_idx": round(float(theabrownin_idx), 12), "total_valid_samples": int(total_valid_samples),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
