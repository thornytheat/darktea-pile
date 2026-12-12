"""Equivalence tests under empty probes and zero variance, plus O(N) resource guardrails."""

from __future__ import annotations

import math
import unittest

from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.service import FermentReduceService
from darktea_pile.heap_sampler.contracts import LayerSlice, ProbeReading
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.moisture_accum.service import MoistureAccumService
from darktea_pile.polyphenol_norm.service import PolyphenolNormService

PILE = "pile-const-07"
ROOM = "room-const-01"


def _constant_reading(seq: int) -> ProbeReading:
    # Identical temp/moisture/polyphenol across samples -> zero variance on every feature.
    return ProbeReading(
        cellar_room=ROOM,
        pile_id=PILE,
        turn_cycle=1,
        layer_depth_cm=45,
        probe_id=f"qc-{seq % 3}",
        sample_seq=seq,
        timestamp_s=4000.0 + seq * 5.0,
        core_temp_c=58.0,
        leaf_moisture=0.30,
        polyphenol_pct=0.16,
        microbial_load=50_000.0,
        observed_theabrownin=0.40 + (seq % 2) * 0.01,
        valid_mask=True,
    )


class TestEmptyAndZeroVarianceEquivalence(unittest.TestCase):
    def setUp(self) -> None:
        self.sampler = HeapSamplerService()
        self.data = [_constant_reading(i) for i in range(12)]

    def _run(self, microbatch_size: int, shard_count: int, pad_to_size: int | None):
        store = CellarStoreService(db_path=":memory:")
        try:
            reducer = FermentReduceService(PolyphenolNormService())
            accum = MoistureAccumService(store, reducer)
            rule = store.get_active_rule_version()
            part = self.sampler.sample_partition(
                self.data,
                microbatch_size=microbatch_size,
                shard_count=shard_count,
                pad_to_size=pad_to_size,
                poison_pad_value=float("nan"),
            )
            _, micros, report = reducer.reduce_slices_with_rule(part.slices, rule)
            receipts = accum.apply_microbatch_sequence(
                f"equiv-{microbatch_size}-{shard_count}-{pad_to_size}", micros
            )
            grad = report.pile_gradients[0]
            cp = receipts[0].checkpoint
            return grad.reduction_digest, grad.mean_grad, cp.weights_tuple(), cp.theabrownin_idx, grad.valid_count
        finally:
            store.close()

    def test_split_microbatch_single_and_padded_shards_match_whole_batch(self) -> None:
        baseline = self._run(12, 1, None)
        for case in (
            self._run(3, 1, None),
            self._run(1, 1, None),
            self._run(4, 3, 8),
        ):
            self.assertEqual(case[0], baseline[0])
            self.assertEqual(case[4], baseline[4])
            self.assertEqual(case[1], baseline[1])
            self.assertEqual(case[2], baseline[2])
            self.assertEqual(case[3], baseline[3])
            for a, b in zip(case[1], baseline[1]):
                self.assertAlmostEqual(a, b, places=13)

    def test_all_masked_slice_yields_finite_zero_gradient_and_no_nan(self) -> None:
        part = self.sampler.sample_partition(
            self.data[:4], microbatch_size=4, pad_to_size=10, poison_pad_value=float("inf")
        )
        empty_readings = tuple(r for r in part.slices[0].readings if not r.valid_mask)
        empty_slice = LayerSlice("empty:0", ROOM, PILE, 1, 0, empty_readings, 0, len(empty_readings))

        store = CellarStoreService(db_path=":memory:")
        try:
            reducer = FermentReduceService(PolyphenolNormService())
            rule = store.get_active_rule_version()
            _, _, report = reducer.reduce_slices_with_rule([empty_slice], rule)
            grad = report.pile_gradients[0]
            self.assertEqual(grad.valid_count, 0)
            self.assertEqual(grad.mean_grad, (0.0, 0.0, 0.0, 0.0, 0.0))
            self.assertTrue(all(math.isfinite(v) for v in grad.mean_grad))
        finally:
            store.close()

    def test_linear_benchmark_keeps_throughput_and_peak_memory_bounded(self) -> None:
        from darktea_pile.aroma_sentinel.service import AromaSentinelService
        from darktea_pile.brew_probe.service import BrewProbeService

        store = CellarStoreService(db_path=":memory:")
        try:
            sampler = HeapSamplerService()
            norm = PolyphenolNormService()
            reducer = FermentReduceService(norm)
            accum = MoistureAccumService(store, reducer)
            sentinel = AromaSentinelService(store, accum)
            probe = BrewProbeService(store, sampler, norm, reducer, accum, sentinel)
            report = probe.run_linear_benchmark(items=512, batch_size=32)
            self.assertTrue(report.linear_verified)
            self.assertLessEqual(report.time_scaling_ratio, 4.0)
            self.assertLessEqual(report.memory_scaling_ratio, 3.5)
            self.assertGreater(report.throughput_items_per_s, 0.0)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
