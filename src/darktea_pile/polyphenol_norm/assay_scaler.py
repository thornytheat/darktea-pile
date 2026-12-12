"""Anti-cancellation shifted statistics, sentinel probe isolation, and clamped scaling kernel."""

from __future__ import annotations

import math
from typing import Sequence

from darktea_pile.heap_sampler.contracts import LayerSlice, ProbeReading

from .contracts import (
    AssayFeatureVector,
    AssayRuleConfig,
    LayerNormSummary,
    NormalizedProbe,
    ShiftedMomentStats,
)

SENTINEL_CODES = (-999.0, -9999.0, 9999.0)


def _is_sentinel_or_nonfinite(value: float) -> bool:
    return (not math.isfinite(value)) or any(abs(value - code) < 1e-6 for code in SENTINEL_CODES)


def validate_probe_physics(reading: ProbeReading, config: AssayRuleConfig) -> str | None:
    """Return isolation reason if a probe reading is a sensor fault or sentinel, else None."""
    for name, val in (
        ("core_temp_c", reading.core_temp_c),
        ("leaf_moisture", reading.leaf_moisture),
        ("polyphenol_pct", reading.polyphenol_pct),
        ("microbial_load", reading.microbial_load),
        ("observed_theabrownin", reading.observed_theabrownin),
    ):
        if _is_sentinel_or_nonfinite(val):
            return f"sentinel_or_nonfinite:{name}"
    if not (config.temp_min_c <= reading.core_temp_c <= config.temp_max_c):
        return f"out_of_range:core_temp_c={reading.core_temp_c}"
    if not (config.moisture_min <= reading.leaf_moisture <= config.moisture_max):
        return f"out_of_range:leaf_moisture={reading.leaf_moisture}"
    if not (config.polyphenol_min <= reading.polyphenol_pct <= config.polyphenol_max):
        return f"out_of_range:polyphenol_pct={reading.polyphenol_pct}"
    if reading.microbial_load < 0.0:
        return f"out_of_range:microbial_load={reading.microbial_load}"
    if not (0.0 <= reading.observed_theabrownin <= 1.0):
        return f"out_of_range:observed_theabrownin={reading.observed_theabrownin}"
    return None


def compute_shifted_moment_stats(values: Sequence[float], variance_floor: float = 1e-10) -> ShiftedMomentStats:
    """Compute anchor-shifted mean and variance with zero-variance protection."""
    n = len(values)
    if n == 0:
        return ShiftedMomentStats(0, 0.0, 0.0, 0.0, 0.0, True)
    anchor = float(values[0])
    shifted = [float(v) - anchor for v in values]
    mean_shift = math.fsum(shifted) / n
    mean = anchor + mean_shift
    variance = math.fsum((d - mean_shift) * (d - mean_shift) for d in shifted) / n
    if variance <= variance_floor:
        return ShiftedMomentStats(n, anchor, mean, 0.0, 0.0, True)
    return ShiftedMomentStats(n, anchor, mean, variance, math.sqrt(variance), False)


def standardize_shifted_series(values: Sequence[float], variance_floor: float = 1e-10) -> tuple[list[float], ShiftedMomentStats]:
    """Standardize a numeric sequence safely under large baseline offset or constant values."""
    stats = compute_shifted_moment_stats(values, variance_floor=variance_floor)
    if stats.count == 0 or stats.zero_variance_guarded:
        return [0.0 for _ in values], stats
    inv_std = 1.0 / stats.std
    return [(float(v) - stats.mean) * inv_std for v in values], stats


def scale_probe_features(reading: ProbeReading, config: AssayRuleConfig) -> AssayFeatureVector:
    """Apply deterministic rule-anchored scaling with log-clamped microbial load."""
    floor_span = math.sqrt(config.variance_floor)
    temp_scaled = (reading.core_temp_c - config.temp_baseline_c) / max(config.temp_span_c, floor_span)
    moisture_scaled = (reading.leaf_moisture - config.moisture_baseline) / max(config.moisture_span, floor_span)
    polyphenol_scaled = (reading.polyphenol_pct - config.polyphenol_baseline) / max(config.polyphenol_span, floor_span)
    clamped_microbe = min(max(reading.microbial_load, 0.0), config.microbial_cap)
    microbial_scaled = math.log1p(clamped_microbe) / math.log1p(max(config.microbial_cap, 1.0))
    return AssayFeatureVector(temp_scaled, moisture_scaled, polyphenol_scaled, microbial_scaled)


def normalize_layer_slice(layer_slice: LayerSlice, config: AssayRuleConfig) -> LayerNormSummary:
    """Normalize valid probes while enforcing strict zero contribution for padded/sentinel slots."""
    zero_vec = AssayFeatureVector(0.0, 0.0, 0.0, 0.0)
    out_probes: list[NormalizedProbe] = []
    active_temps, active_moistures, active_polyphenols = [], [], []
    padded_ignored = sentinel_isolated = 0

    for reading in layer_slice.readings:
        if not reading.valid_mask:
            padded_ignored += 1
            out_probes.append(
                NormalizedProbe(
                    reading.canonical_key(), reading.cellar_room, reading.pile_id, reading.turn_cycle,
                    reading.probe_id, config.rule_version, zero_vec, 0.0, 0.0, False, "padded_empty_slot",
                )
            )
            continue
        reason = validate_probe_physics(reading, config)
        if reason is not None:
            sentinel_isolated += 1
            out_probes.append(
                NormalizedProbe(
                    reading.canonical_key(), reading.cellar_room, reading.pile_id, reading.turn_cycle,
                    reading.probe_id, config.rule_version, zero_vec, 0.0, 0.0, False, reason,
                )
            )
            continue
        vec = scale_probe_features(reading, config)
        active_temps.append(reading.core_temp_c)
        active_moistures.append(reading.leaf_moisture)
        active_polyphenols.append(reading.polyphenol_pct)
        out_probes.append(
            NormalizedProbe(
                reading.canonical_key(), reading.cellar_room, reading.pile_id, reading.turn_cycle,
                reading.probe_id, config.rule_version, vec, reading.observed_theabrownin, reading.core_temp_c, True, "",
            )
        )

    return LayerNormSummary(
        layer_slice.slice_id, layer_slice.pile_id, layer_slice.cellar_room, layer_slice.turn_cycle,
        config.rule_version, tuple(out_probes), len(active_temps), padded_ignored, sentinel_isolated,
        compute_shifted_moment_stats(active_temps, config.variance_floor),
        compute_shifted_moment_stats(active_moistures, config.variance_floor),
        compute_shifted_moment_stats(active_polyphenols, config.variance_floor),
    )
