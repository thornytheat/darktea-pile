"""Unit tests for darktea_pile.brew_probe."""

from __future__ import annotations

import unittest

from darktea_pile.aroma_sentinel.service import AromaSentinelService
from darktea_pile.brew_probe.service import BrewProbeService
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.service import FermentReduceService
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.moisture_accum.service import MoistureAccumService
from darktea_pile.polyphenol_norm.service import PolyphenolNormService


class TestBrewProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CellarStoreService(db_path=":memory:")
        self.sampler = HeapSamplerService()
        self.norm = PolyphenolNormService()
        self.reducer = FermentReduceService(self.norm)
        self.accum = MoistureAccumService(self.store, self.reducer)
        self.sentinel = AromaSentinelService(self.store, self.accum)
        self.probe = BrewProbeService(
            self.store, self.sampler, self.norm, self.reducer, self.accum, self.sentinel
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_five_mode_equivalence_replay_passes_within_tolerance(self) -> None:
        report = self.probe.run_five_mode_replay(tolerance=1e-12)
        self.assertTrue(report.all_modes_equivalent)
        self.assertLessEqual(report.max_observed_drift, 1e-12)
        self.assertEqual(len(report.modes), 5)
        digests = {row.reduction_digest for row in report.modes}
        self.assertEqual(len(digests), 1)

    def test_five_mode_replay_verifies_version_swap_isolation(self) -> None:
        report = self.probe.run_five_mode_replay()
        self.assertTrue(report.version_swap_isolated)
        self.assertGreaterEqual(report.isolated_dirty_slices, 1)

    def test_reconcile_audit_balanced_after_commits_and_retraction(self) -> None:
        readings = self.probe.generate_workshop_readings(item_count=16)
        rule = self.store.get_active_rule_version()
        s1 = self.sampler.sample_partition(readings[:8], microbatch_size=4).slices
        s2 = self.sampler.sample_partition(readings[8:], microbatch_size=4).slices

        _, m1, _ = self.reducer.reduce_slices_with_rule(s1, rule)
        self.sentinel.screen_and_commit_micros("audit-b1", m1)
        cp = self.store.get_checkpoint("pile-anhua-01")
        assert cp is not None
        _, m2, _ = self.reducer.reduce_slices_with_rule(
            s2, rule, weights_by_pile={"pile-anhua-01": cp.weights_tuple()}
        )
        self.sentinel.screen_and_commit_micros("audit-b2", m2)
        self.sentinel.retract_late_batch("audit-b2")

        summary = self.probe.audit_reconcile("pile-anhua-01")
        self.assertTrue(summary.balanced)
        self.assertEqual(summary.committed_batches, 1)
        self.assertEqual(summary.retracted_batches, 1)
        self.assertLessEqual(summary.max_weight_drift, 1e-11)

    def test_reconcile_audit_handles_uninitialized_pile(self) -> None:
        summary = self.probe.audit_reconcile("pile-unseen-99")
        self.assertTrue(summary.balanced)
        self.assertEqual(summary.committed_batches, 0)
        self.assertEqual(summary.checkpoint_revision, 0)

    def test_linear_benchmark_reports_throughput_p95_and_memory(self) -> None:
        report = self.probe.run_linear_benchmark(items=256, batch_size=32)
        self.assertEqual(report.items, 256)
        self.assertGreater(report.throughput_items_per_s, 0.0)
        self.assertGreaterEqual(report.p95_batch_ms, 0.0)
        self.assertGreater(report.peak_memory_kb, 0.0)
        self.assertTrue(report.linear_verified)

    def test_workshop_generator_is_deterministic_across_calls(self) -> None:
        a = self.probe.generate_workshop_readings(item_count=12, turn_cycle=3)
        b = self.probe.generate_workshop_readings(item_count=12, turn_cycle=3)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
