"""Public contracts for reconciliation audits, 5-mode equivalence replay, and O(N) benchmarks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ReconcileAuditSummary:
    pile_id: str
    rule_version: str
    committed_batches: int
    retracted_batches: int
    quarantined_shards: int
    checkpoint_revision: int
    max_weight_drift: float
    theabrownin_drift: float
    balanced: bool
    checkpoint_digest: str
    reconcile_digest: str
    pending_review_batches: int = 0
    corroborated_batches: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ModeEquivalenceRow:
    mode: str
    slice_count: int
    valid_samples: int
    max_grad_diff: float
    max_weight_diff: float
    theabrownin_diff: float
    reduction_digest: str
    checkpoint_digest: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EquivalenceReplayReport:
    baseline_mode: str
    sample_count: int
    max_observed_drift: float
    tolerance: float
    all_modes_equivalent: bool
    version_swap_isolated: bool
    isolated_dirty_slices: int
    modes: tuple[ModeEquivalenceRow, ...]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["modes"] = [m.to_dict() for m in self.modes]
        return data


@dataclass(frozen=True)
class LinearBenchReport:
    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_s: float
    p95_batch_ms: float
    peak_memory_kb: float
    half_items: int
    half_elapsed_ms: float
    half_peak_memory_kb: float
    time_scaling_ratio: float
    memory_scaling_ratio: float
    linear_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
