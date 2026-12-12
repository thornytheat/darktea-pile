"""Unit tests for darktea_pile.ferment_reduce."""

from __future__ import annotations

import math
import unittest

from darktea_pile.cellar_store.contracts import RuleVersionRecord
from darktea_pile.ferment_reduce.service import FermentReduceService
from darktea_pile.heap_sampler.contracts import ProbeReading
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.polyphenol_norm.service import PolyphenolNormService


def _sample_stream(count: int = 24) -> list[ProbeReading]:
    out: list[ProbeReading] = []
    for i in range(count):
        out.append(
            ProbeReading(
                cellar_room="room-east-01",
                pile_id="pile-anhua-07",
                turn_cycle=2,
                layer_depth_cm=(15, 45, 80)[i % 3],
                probe_id=f"pr-{i % 4:02d}",
                sample_seq=i,
                timestamp_s=2000.0 + i * 10.0,
                core_temp_c=53.0 + (i % 7) * 1.15,
                leaf_moisture=0.25 + (i % 5) * 0.015,
                polyphenol_pct=0.14 + (i % 6) * 0.008,
                microbial_load=30_000.0 + i * 4_500.0,
                observed_theabrownin=0.35 + (i % 8) * 0.04,
                valid_mask=True,
            )
        )
    return out


class TestFermentReduce(unittest.TestCase):
    def setUp(self) -> None:
        self.sampler = HeapSamplerService()
        self.norm = PolyphenolNormService()
        self.reducer = FermentReduceService(self.norm)
        self.rule = RuleVersionRecord(rule_version="v1.0.0", status="ACTIVE")
        self.weights = {"pile-anhua-07": (0.12, -0.05, 0.08, 0.03, 0.20)}

    def test_single_vs_microbatch_vs_full_batch_equivalence(self) -> None:
        data = _sample_stream(24)
        _, _, rep_full = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(data, microbatch_size=24).slices,
            self.rule,
            weights_by_pile=self.weights,
        )
        _, _, rep_mb = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(data, microbatch_size=4).slices,
            self.rule,
            weights_by_pile=self.weights,
        )
        _, _, rep_single = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(data, microbatch_size=1).slices,
            self.rule,
            weights_by_pile=self.weights,
        )
        g_full = rep_full.pile_gradients[0]
        g_mb = rep_mb.pile_gradients[0]
        g_single = rep_single.pile_gradients[0]
        for a, b, c in zip(g_full.mean_grad, g_mb.mean_grad, g_single.mean_grad):
            self.assertAlmostEqual(a, b, places=13)
            self.assertAlmostEqual(a, c, places=13)
        self.assertEqual(g_full.reduction_digest, g_mb.reduction_digest)
        self.assertEqual(g_full.reduction_digest, g_single.reduction_digest)

    def test_shuffled_order_and_padded_multi_shard_equivalence(self) -> None:
        data = _sample_stream(24)
        shuffled = list(reversed(data))
        _, _, rep_base = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(data, microbatch_size=24).slices,
            self.rule,
            weights_by_pile=self.weights,
        )
        _, _, rep_shuf = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(shuffled, microbatch_size=5).slices,
            self.rule,
            weights_by_pile=self.weights,
        )
        _, _, rep_pad_shard = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition(
                data, microbatch_size=4, shard_count=3, pad_to_size=8, poison_pad_value=float("nan")
            ).slices,
            self.rule,
            weights_by_pile=self.weights,
        )
        g0 = rep_base.pile_gradients[0]
        for other in (rep_shuf.pile_gradients[0], rep_pad_shard.pile_gradients[0]):
            self.assertEqual(other.valid_count, 24)
            self.assertEqual(other.reduction_digest, g0.reduction_digest)
            for x, y in zip(g0.mean_grad, other.mean_grad):
                self.assertAlmostEqual(x, y, places=13)

    def test_all_masked_slice_yields_zero_gradient(self) -> None:
        data = _sample_stream(2)
        part = self.sampler.sample_partition(data, microbatch_size=2, pad_to_size=4)
        only_pad = [r for r in part.slices[0].readings if not r.valid_mask]
        from darktea_pile.heap_sampler.contracts import LayerSlice

        empty_slice = LayerSlice(
            slice_id="empty:0",
            cellar_room="room-east-01",
            pile_id="pile-anhua-07",
            turn_cycle=2,
            shard_index=0,
            readings=tuple(only_pad),
            valid_slots=0,
            padded_slots=len(only_pad),
        )
        _, _, rep = self.reducer.reduce_slices_with_rule([empty_slice], self.rule)
        g = rep.pile_gradients[0]
        self.assertEqual(g.valid_count, 0)
        self.assertEqual(g.mean_grad, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_shard_weight_downweighting_scales_contribution(self) -> None:
        data = _sample_stream(8)
        part = self.sampler.sample_partition(data, microbatch_size=4)
        _, micros, _ = self.reducer.reduce_slices_with_rule(part.slices, self.rule)
        only_first = self.reducer.merge_micros(
            micros, shard_weights={micros[0].slice_id: 1.0, micros[1].slice_id: 0.0}
        )
        self.assertEqual(only_first[0].valid_count, 4)
        for a, b in zip(only_first[0].mean_grad, micros[0].mean_grad):
            self.assertAlmostEqual(a, b, places=13)

    def test_exact_decimal_checksum_matches_compensated_sum(self) -> None:
        vals = [1e16, 1.0, -1e16, 2.5, -0.5]
        chk = self.reducer.decimal_checksum(vals)
        self.assertEqual(chk, "3.000000000000")
        self.assertAlmostEqual(math.fsum(vals), 3.0, places=12)

    def test_l2_norm_accuracy(self) -> None:
        norm = self.reducer.gradient_l2_norm((3.0, 4.0, 0.0, 0.0, 0.0))
        self.assertAlmostEqual(norm, 5.0, places=13)


if __name__ == "__main__":
    unittest.main()
