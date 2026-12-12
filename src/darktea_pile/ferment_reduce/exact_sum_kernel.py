"""Canonical key-ordered exact compensated summation kernel for gradient reduction."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal
import math
from typing import Iterable, Sequence

from darktea_pile.polyphenol_norm.contracts import LayerNormSummary, NormalizedProbe

from .contracts import MicroGradient, ReducedPileGradient, compute_reduction_digest

ZERO_GRAD = (0.0, 0.0, 0.0, 0.0, 0.0)


def exact_l2_norm(vec: Sequence[float]) -> float:
    """Compute exact L2 norm using extended-precision fsum of squares."""
    return math.sqrt(math.fsum(v * v for v in vec))


def _probe_grad_components(
    probe: NormalizedProbe, weights: tuple[float, float, float, float, float]
) -> tuple[tuple[float, float, float, float, float], float]:
    ft, fm, fp, fmic = probe.features.as_tuple()
    wt, wm, wp, wmic, bias = weights
    pred = math.fsum((wt * ft, wm * fm, wp * fp, wmic * fmic, bias))
    err = pred - probe.observed_theabrownin
    scale = 2.0 * err
    return (scale * ft, scale * fm, scale * fp, scale * fmic, scale), err * err


def reduce_norm_summary(
    summary: LayerNormSummary, weights: tuple[float, float, float, float, float]
) -> MicroGradient:
    """Reduce a normalized layer slice into a deterministic micro-gradient."""
    active_probes = sorted((p for p in summary.probes if p.active), key=lambda p: p.canonical_key)
    ignored = len(summary.probes) - len(active_probes)
    if not active_probes:
        digest = compute_reduction_digest(summary.pile_id, summary.rule_version, 0, ZERO_GRAD, 0.0)
        return MicroGradient(
            summary.slice_id, summary.pile_id, summary.cellar_room, summary.turn_cycle,
            summary.rule_version, 0, ignored, ZERO_GRAD, ZERO_GRAD, 0.0, 0.0, 0.0, 0.0, digest,
        )

    cols: list[list[float]] = [[], [], [], [], []]
    sq_errs, obs_vals, max_temp = [], [], 0.0
    for probe in active_probes:
        grad, sq_err = _probe_grad_components(probe, weights)
        for idx in range(5):
            cols[idx].append(grad[idx])
        sq_errs.append(sq_err)
        obs_vals.append(probe.observed_theabrownin)
        if probe.raw_core_temp_c > max_temp:
            max_temp = probe.raw_core_temp_c

    count = len(active_probes)
    sum_grad = tuple(math.fsum(cols[i]) for i in range(5))  # type: ignore[assignment]
    mean_grad = tuple(sum_grad[i] / count for i in range(5))  # type: ignore[assignment]
    sum_sq, sum_obs = math.fsum(sq_errs), math.fsum(obs_vals)
    digest = compute_reduction_digest(summary.pile_id, summary.rule_version, count, mean_grad, sum_obs / count)
    return MicroGradient(
        summary.slice_id, summary.pile_id, summary.cellar_room, summary.turn_cycle, summary.rule_version,
        count, ignored, sum_grad, mean_grad, sum_sq, sum_obs, max_temp, exact_l2_norm(mean_grad), digest,
    )


def merge_micro_gradients(
    micro_grads: Iterable[MicroGradient], shard_weights: dict[str, float] | None = None
) -> list[ReducedPileGradient]:
    """Merge micro-gradients across shards/microbatches with order-invariant fsum."""
    grouped: dict[tuple[str, str, int, str], list[MicroGradient]] = defaultdict(list)
    for mg in micro_grads:
        grouped[(mg.cellar_room, mg.pile_id, mg.turn_cycle, mg.rule_version)].append(mg)

    results: list[ReducedPileGradient] = []
    for room, pile_id, turn_cycle, rule_version in sorted(grouped.keys()):
        items = sorted(grouped[(room, pile_id, turn_cycle, rule_version)], key=lambda g: g.slice_id)
        weighted_counts, sq_parts, obs_parts = [], [], []
        grad_cols: list[list[float]] = [[], [], [], [], []]
        valid_total = ignored_total = 0
        max_temp = 0.0

        for mg in items:
            factor = 1.0 if shard_weights is None else float(shard_weights.get(mg.slice_id, 1.0))
            ignored_total += mg.ignored_count
            if factor <= 0.0 or mg.valid_count == 0:
                continue
            valid_total += mg.valid_count
            weighted_counts.append(mg.valid_count * factor)
            for idx in range(5):
                grad_cols[idx].append(mg.sum_grad[idx] * factor)
            sq_parts.append(mg.sum_squared_err * factor)
            obs_parts.append(mg.sum_observed_theabrownin * factor)
            max_temp = max(max_temp, mg.max_core_temp_c)

        eff_w = math.fsum(weighted_counts)
        if eff_w <= 0.0 or valid_total == 0:
            sum_grad = mean_grad = ZERO_GRAD
            mse = mean_obs = 0.0
        else:
            sum_grad = tuple(math.fsum(grad_cols[i]) for i in range(5))  # type: ignore[assignment]
            mean_grad = tuple(sum_grad[i] / eff_w for i in range(5))  # type: ignore[assignment]
            mse, mean_obs = math.fsum(sq_parts) / eff_w, math.fsum(obs_parts) / eff_w

        digest = compute_reduction_digest(pile_id, rule_version, valid_total, mean_grad, mean_obs)
        results.append(
            ReducedPileGradient(
                pile_id, room, turn_cycle, rule_version, len(items), valid_total, ignored_total,
                sum_grad, mean_grad, mse, mean_obs, max_temp, exact_l2_norm(mean_grad), digest,
            )
        )
    return results


def exact_decimal_sum(values: Iterable[float]) -> Decimal:
    """High-precision Decimal cross-check sum for reconciliation diagnostics."""
    total = Decimal("0")
    for v in values:
        total += Decimal(repr(float(v)))
    return total
