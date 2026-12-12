"""Public service facade for biochemical probe feature scaling and shifted-moment analysis."""

from __future__ import annotations

from typing import Iterable, Sequence

from darktea_pile.cellar_store.contracts import RuleVersionRecord
from darktea_pile.heap_sampler.contracts import LayerSlice

from .assay_scaler import (
    compute_shifted_moment_stats,
    normalize_layer_slice,
    standardize_shifted_series,
)
from .contracts import AssayRuleConfig, LayerNormSummary, ShiftedMomentStats


class PolyphenolNormService:
    """Service translating versioned cellar rules into stable normalized layer summaries."""

    def build_config(self, rule_record: RuleVersionRecord) -> AssayRuleConfig:
        return AssayRuleConfig.from_rule_record(rule_record)

    def normalize_slice(
        self,
        layer_slice: LayerSlice,
        rule_record: RuleVersionRecord,
    ) -> LayerNormSummary:
        config = self.build_config(rule_record)
        return normalize_layer_slice(layer_slice, config)

    def normalize_slices(
        self,
        slices: Iterable[LayerSlice],
        rule_record: RuleVersionRecord,
    ) -> list[LayerNormSummary]:
        config = self.build_config(rule_record)
        return [normalize_layer_slice(sl, config) for sl in slices]

    def shifted_stats(
        self, values: Sequence[float], variance_floor: float = 1e-10
    ) -> ShiftedMomentStats:
        return compute_shifted_moment_stats(values, variance_floor=variance_floor)

    def standardize_series(
        self, values: Sequence[float], variance_floor: float = 1e-10
    ) -> tuple[list[float], ShiftedMomentStats]:
        return standardize_shifted_series(values, variance_floor=variance_floor)
