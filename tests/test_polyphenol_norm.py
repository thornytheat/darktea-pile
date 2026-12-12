"""Unit tests for darktea_pile.polyphenol_norm."""

from __future__ import annotations

import math
import unittest

from darktea_pile.cellar_store.contracts import RuleVersionRecord
from darktea_pile.heap_sampler.contracts import ProbeReading
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.polyphenol_norm.service import PolyphenolNormService


def _reading(
    seq: int,
    temp: float = 56.0,
    moisture: float = 0.28,
    polyphenol: float = 0.16,
    microbial: float = 25_000.0,
    tb: float = 0.40,
    valid: bool = True,
) -> ProbeReading:
    return ProbeReading(
        cellar_room="room-west-02",
        pile_id="pile-fuzhuan-03",
        turn_cycle=1,
        layer_depth_cm=45,
        probe_id=f"p-{seq:02d}",
        sample_seq=seq,
        timestamp_s=1000.0 + seq,
        core_temp_c=temp,
        leaf_moisture=moisture,
        polyphenol_pct=polyphenol,
        microbial_load=microbial,
        observed_theabrownin=tb,
        valid_mask=valid,
    )


class TestPolyphenolNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.sampler = HeapSamplerService()
        self.norm = PolyphenolNormService()
        self.rule = RuleVersionRecord(rule_version="v1.0.0", status="ACTIVE")

    def test_shifted_variance_avoids_catastrophic_cancellation(self) -> None:
        base = 1_000_000.0
        series = [base + 1e-4, base + 2e-4, base + 3e-4, base + 4e-4, base + 5e-4]
        stats = self.norm.shifted_stats(series, variance_floor=1e-18)
        expected_var = 2e-8
        self.assertFalse(stats.zero_variance_guarded)
        self.assertAlmostEqual(stats.mean, base + 3e-4, places=10)
        self.assertAlmostEqual(stats.variance, expected_var, places=14)

    def test_zero_variance_guard_returns_finite_zeros(self) -> None:
        constant_temps = [58.25, 58.25, 58.25, 58.25]
        z_vals, stats = self.norm.standardize_series(constant_temps, variance_floor=1e-10)
        self.assertTrue(stats.zero_variance_guarded)
        self.assertEqual(stats.variance, 0.0)
        self.assertEqual(z_vals, [0.0, 0.0, 0.0, 0.0])

    def test_sentinel_and_nonfinite_probes_isolated_with_zero_features(self) -> None:
        readings = [
            _reading(0, temp=57.0),
            _reading(1, temp=-999.0),
            _reading(2, moisture=float("nan")),
            _reading(3, polyphenol=0.95),
            _reading(4, temp=59.0),
        ]
        part = self.sampler.sample_partition(readings, microbatch_size=8)
        summary = self.norm.normalize_slice(part.slices[0], self.rule)
        self.assertEqual(summary.active_count, 2)
        self.assertEqual(summary.sentinel_isolated_count, 3)
        isolated = [p for p in summary.probes if not p.active]
        self.assertEqual(len(isolated), 3)
        for p in isolated:
            self.assertEqual(p.features.as_tuple(), (0.0, 0.0, 0.0, 0.0))
            self.assertTrue(p.isolation_reason)

    def test_padded_empty_slots_have_strict_zero_contribution(self) -> None:
        readings = [_reading(0, temp=54.0), _reading(1, temp=60.0)]
        unpadded = self.sampler.sample_partition(readings, microbatch_size=4)
        padded = self.sampler.sample_partition(
            readings, microbatch_size=4, pad_to_size=8, poison_pad_value=float("inf")
        )
        s_clean = self.norm.normalize_slice(unpadded.slices[0], self.rule)
        s_pad = self.norm.normalize_slice(padded.slices[0], self.rule)
        self.assertEqual(s_pad.active_count, s_clean.active_count)
        self.assertEqual(s_pad.padded_ignored_count, 6)
        self.assertEqual(s_pad.temp_stats.mean, s_clean.temp_stats.mean)
        self.assertEqual(s_pad.temp_stats.variance, s_clean.temp_stats.variance)

    def test_extreme_microbial_load_clamped_in_log_domain(self) -> None:
        readings = [
            _reading(0, microbial=1e18),
            _reading(1, microbial=self.rule.microbial_cap),
        ]
        part = self.sampler.sample_partition(readings, microbatch_size=4)
        summary = self.norm.normalize_slice(part.slices[0], self.rule)
        self.assertEqual(summary.active_count, 2)
        f0 = summary.probes[0].features.microbial_scaled
        f1 = summary.probes[1].features.microbial_scaled
        self.assertTrue(math.isfinite(f0))
        self.assertAlmostEqual(f0, 1.0, places=12)
        self.assertAlmostEqual(f0, f1, places=12)

    def test_rule_version_change_propagates_to_feature_baselines(self) -> None:
        readings = [_reading(0, temp=60.0)]
        part = self.sampler.sample_partition(readings, microbatch_size=4)
        rule_v2 = RuleVersionRecord(rule_version="v2.0.0", status="ACTIVE", temp_baseline_c=60.0)
        s1 = self.norm.normalize_slice(part.slices[0], self.rule)
        s2 = self.norm.normalize_slice(part.slices[0], rule_v2)
        self.assertNotAlmostEqual(s1.probes[0].features.temp_scaled, 0.0, places=6)
        self.assertAlmostEqual(s2.probes[0].features.temp_scaled, 0.0, places=12)
        self.assertEqual(s2.rule_version, "v2.0.0")


if __name__ == "__main__":
    unittest.main()
