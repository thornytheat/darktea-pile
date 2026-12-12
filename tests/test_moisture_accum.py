"""Unit tests for darktea_pile.moisture_accum."""

from __future__ import annotations

import math
import unittest

from darktea_pile.cellar_store.contracts import (
    IdempotencyConflictError,
    OptimisticLockError,
    RuleVersionRecord,
    VersionMismatchError,
)
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.service import FermentReduceService
from darktea_pile.heap_sampler.contracts import ProbeReading
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.moisture_accum.contracts import AccumulationSchedule
from darktea_pile.moisture_accum.service import MoistureAccumService


def _build_readings(n: int = 16, turn_cycle: int = 1) -> list[ProbeReading]:
    return [
        ProbeReading(
            cellar_room="room-south-01",
            pile_id="pile-liubao-02",
            turn_cycle=turn_cycle,
            layer_depth_cm=(15, 45, 80)[i % 3],
            probe_id=f"pb-{i % 4}",
            sample_seq=i,
            timestamp_s=3000.0 + i * 5.0,
            core_temp_c=54.0 + (i % 6) * 1.4,
            leaf_moisture=0.26 + (i % 4) * 0.02,
            polyphenol_pct=0.17 - (i % 5) * 0.01,
            microbial_load=50_000.0 + i * 3_000.0,
            observed_theabrownin=0.45 + (i % 4) * 0.05,
            valid_mask=True,
        )
        for i in range(n)
    ]


class TestMoistureAccum(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CellarStoreService(db_path=":memory:")
        self.sampler = HeapSamplerService()
        self.reducer = FermentReduceService()
        self.accum = MoistureAccumService(self.store, self.reducer)

    def tearDown(self) -> None:
        self.store.close()

    def test_microbatch_accumulation_matches_full_batch_step(self) -> None:
        data = _build_readings(16)
        rule = self.store.get_active_rule_version()

        store_full = CellarStoreService(db_path=":memory:")
        try:
            acc_full = MoistureAccumService(store_full, self.reducer)
            _, micros_full, _ = self.reducer.reduce_slices_with_rule(
                self.sampler.sample_partition(data, microbatch_size=16).slices, rule
            )
            _, micros_mb, _ = self.reducer.reduce_slices_with_rule(
                self.sampler.sample_partition(data, microbatch_size=4).slices, rule
            )
            r_full = acc_full.apply_microbatch_sequence("b-full", micros_full)[0]
            r_mb = self.accum.apply_microbatch_sequence("b-mb", micros_mb)[0]
            self.assertEqual(r_full.checkpoint.state_digest, r_mb.checkpoint.state_digest)
            for a, b in zip(r_full.checkpoint.weights_tuple(), r_mb.checkpoint.weights_tuple()):
                self.assertAlmostEqual(a, b, places=13)
        finally:
            store_full.close()

    def test_gradient_l2_clipping_bounds_norm(self) -> None:
        big_grad = (6.0, 8.0, 0.0, 0.0, 0.0)
        clipped, raw_norm, clipped_norm, was_clipped = self.accum.clip_grad(big_grad, max_norm=1.5)
        self.assertTrue(was_clipped)
        self.assertAlmostEqual(raw_norm, 10.0, places=12)
        self.assertAlmostEqual(clipped_norm, 1.5, places=12)
        self.assertAlmostEqual(math.hypot(clipped[0], clipped[1]), 1.5, places=12)

    def test_turn_cycle_decay_schedule_is_monotone(self) -> None:
        sched = AccumulationSchedule(rule_version="v1.0.0", base_lr=0.10, decay_rate=0.25, min_lr=0.01)
        lrs = [self.accum.schedule_lr(sched, tc) for tc in (0, 1, 2, 5, 50)]
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreater(lrs[1], lrs[2])
        self.assertGreater(lrs[2], lrs[3])
        self.assertEqual(lrs[-1], 0.01)

    def test_stale_rule_version_rejected_before_mutating_checkpoint(self) -> None:
        data = _build_readings(8)
        v1 = self.store.get_active_rule_version()
        _, micros_v1, _ = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(data, microbatch_size=4).slices, v1
        )
        self.store.register_rule_version(
            RuleVersionRecord(rule_version="v2.0.0", status="ACTIVE", base_lr=0.05), activate=True
        )
        with self.assertRaises(VersionMismatchError):
            self.accum.apply_microbatch_sequence("stale-batch", micros_v1)
        self.assertIsNone(self.store.get_checkpoint("pile-liubao-02"))

    def test_idempotent_replay_and_payload_conflict(self) -> None:
        data = _build_readings(8)
        rule = self.store.get_active_rule_version()
        _, _, rep1 = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(data, microbatch_size=8).slices, rule
        )
        first = self.accum.apply_reduced_gradient("batch-idem-1", rep1.pile_gradients[0])
        second = self.accum.apply_reduced_gradient("batch-idem-1", rep1.pile_gradients[0])
        self.assertFalse(first.idempotent_replay)
        self.assertTrue(second.idempotent_replay)
        self.assertEqual(first.checkpoint.revision, second.checkpoint.revision)

        _, _, rep2 = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(_build_readings(4), microbatch_size=4).slices, rule
        )
        with self.assertRaises(IdempotencyConflictError):
            self.accum.apply_reduced_gradient("batch-idem-1", rep2.pile_gradients[0])

    def test_optimistic_lock_conflict_on_stale_revision(self) -> None:
        data = _build_readings(8)
        rule = self.store.get_active_rule_version()
        _, _, rep = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(data, microbatch_size=8).slices, rule
        )
        self.accum.apply_reduced_gradient("b-rev-1", rep.pile_gradients[0])
        with self.assertRaises(OptimisticLockError):
            self.accum.apply_reduced_gradient("b-rev-2", rep.pile_gradients[0], expected_revision=0)


if __name__ == "__main__":
    unittest.main()
