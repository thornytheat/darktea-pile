"""Public service facade for deterministic fermentation microbatch and shard reduction."""

from __future__ import annotations

from typing import Iterable

from darktea_pile.heap_sampler.contracts import LayerSlice
from darktea_pile.polyphenol_norm.contracts import LayerNormSummary
from darktea_pile.polyphenol_norm.service import PolyphenolNormService

from .contracts import MicroGradient, ReducedPileGradient, ShardReduceReport
from .exact_sum_kernel import (
    exact_decimal_sum,
    exact_l2_norm,
    merge_micro_gradients,
    reduce_norm_summary,
)


class FermentReduceService:
    """Orchestrates deterministic per-slice and cross-shard gradient reductions."""

    def __init__(self, norm_service: PolyphenolNormService | None = None) -> None:
        self._norm_service = norm_service or PolyphenolNormService()

    def reduce_summary(
        self,
        summary: LayerNormSummary,
        weights: tuple[float, float, float, float, float],
    ) -> MicroGradient:
        return reduce_norm_summary(summary, weights)

    def reduce_summaries(
        self,
        summaries: Iterable[LayerNormSummary],
        weights_by_pile: dict[str, tuple[float, float, float, float, float]] | None = None,
        shard_weights: dict[str, float] | None = None,
    ) -> ShardReduceReport:
        summary_list = list(summaries)
        default_w = (0.0, 0.0, 0.0, 0.0, 0.0)
        micros = [
            reduce_norm_summary(
                s,
                default_w if weights_by_pile is None else weights_by_pile.get(s.pile_id, default_w),
            )
            for s in summary_list
        ]
        merged = merge_micro_gradients(micros, shard_weights=shard_weights)
        total_valid = sum(g.valid_count for g in merged)
        total_ignored = sum(g.ignored_count for g in merged)
        return ShardReduceReport(
            pile_gradients=tuple(merged),
            total_slices=len(summary_list),
            total_valid_samples=total_valid,
            total_ignored_samples=total_ignored,
        )

    def merge_micros(
        self,
        micros: Iterable[MicroGradient],
        shard_weights: dict[str, float] | None = None,
    ) -> list[ReducedPileGradient]:
        return merge_micro_gradients(micros, shard_weights=shard_weights)

    def reduce_slices_with_rule(
        self,
        slices: Iterable[LayerSlice],
        rule_record,
        weights_by_pile: dict[str, tuple[float, float, float, float, float]] | None = None,
        shard_weights: dict[str, float] | None = None,
    ) -> tuple[list[LayerNormSummary], list[MicroGradient], ShardReduceReport]:
        summaries = self._norm_service.normalize_slices(slices, rule_record)
        default_w = (0.0, 0.0, 0.0, 0.0, 0.0)
        micros = [
            reduce_norm_summary(
                s,
                default_w if weights_by_pile is None else weights_by_pile.get(s.pile_id, default_w),
            )
            for s in summaries
        ]
        merged = merge_micro_gradients(micros, shard_weights=shard_weights)
        report = ShardReduceReport(
            pile_gradients=tuple(merged),
            total_slices=len(summaries),
            total_valid_samples=sum(g.valid_count for g in merged),
            total_ignored_samples=sum(g.ignored_count for g in merged),
        )
        return summaries, micros, report

    def gradient_l2_norm(self, vec: tuple[float, ...]) -> float:
        return exact_l2_norm(vec)

    def decimal_checksum(self, values: Iterable[float]) -> str:
        return f"{exact_decimal_sum(values):.12f}"
