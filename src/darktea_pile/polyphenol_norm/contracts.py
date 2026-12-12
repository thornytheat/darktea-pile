"""Public contracts for dark tea biochemical feature scaling and sentinel isolation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from darktea_pile.cellar_store.contracts import RuleVersionRecord


@dataclass(frozen=True)
class AssayRuleConfig:
    rule_version: str
    temp_baseline_c: float = 55.0
    temp_span_c: float = 15.0
    moisture_baseline: float = 0.28
    moisture_span: float = 0.15
    polyphenol_baseline: float = 0.16
    polyphenol_span: float = 0.10
    microbial_cap: float = 1_000_000.0
    variance_floor: float = 1e-10
    temp_min_c: float = 10.0
    temp_max_c: float = 85.0
    moisture_min: float = 0.05
    moisture_max: float = 0.90
    polyphenol_min: float = 0.01
    polyphenol_max: float = 0.45

    @classmethod
    def from_rule_record(cls, record: RuleVersionRecord) -> AssayRuleConfig:
        return cls(
            rule_version=record.rule_version,
            temp_baseline_c=record.temp_baseline_c,
            moisture_baseline=record.moisture_baseline,
            polyphenol_baseline=record.polyphenol_baseline,
            microbial_cap=record.microbial_cap,
            variance_floor=record.variance_floor,
        )


@dataclass(frozen=True)
class ShiftedMomentStats:
    count: int
    anchor: float
    mean: float
    variance: float
    std: float
    zero_variance_guarded: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AssayFeatureVector:
    temp_scaled: float
    moisture_scaled: float
    polyphenol_scaled: float
    microbial_scaled: float

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (
            self.temp_scaled,
            self.moisture_scaled,
            self.polyphenol_scaled,
            self.microbial_scaled,
        )


@dataclass(frozen=True)
class NormalizedProbe:
    canonical_key: tuple[int, str, str, int, str, int]
    cellar_room: str
    pile_id: str
    turn_cycle: int
    probe_id: str
    rule_version: str
    features: AssayFeatureVector
    observed_theabrownin: float
    raw_core_temp_c: float
    active: bool
    isolation_reason: str = ""


@dataclass(frozen=True)
class LayerNormSummary:
    slice_id: str
    pile_id: str
    cellar_room: str
    turn_cycle: int
    rule_version: str
    probes: tuple[NormalizedProbe, ...]
    active_count: int
    padded_ignored_count: int
    sentinel_isolated_count: int
    temp_stats: ShiftedMomentStats
    moisture_stats: ShiftedMomentStats
    polyphenol_stats: ShiftedMomentStats
