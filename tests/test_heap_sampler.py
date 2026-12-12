"""Unit tests for darktea_pile.heap_sampler."""

from __future__ import annotations

import unittest

from darktea_pile.heap_sampler.contracts import ProbeReading, SamplerError, TurnWindowSpec
from darktea_pile.heap_sampler.service import HeapSamplerService


def _make_probe(
    seq: int,
    ts: float,
    turn_cycle: int = 1,
    depth: int = 45,
    pile_id: str = "pile-anhua-01",
    room: str = "room-east-01",
) -> ProbeReading:
    return ProbeReading(
        cellar_room=room,
        pile_id=pile_id,
        turn_cycle=turn_cycle,
        layer_depth_cm=depth,
        probe_id=f"probe-{depth}-{seq % 3:02d}",
        sample_seq=seq,
        timestamp_s=ts,
        core_temp_c=56.0 + (seq % 4) * 0.5,
        leaf_moisture=0.29,
        polyphenol_pct=0.15,
        microbial_load=45_000.0,
        observed_theabrownin=0.41,
        valid_mask=True,
    )


class TestHeapSampler(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = HeapSamplerService()

    def test_turn_window_half_open_boundary_cutoff(self) -> None:
        window = TurnWindowSpec(turn_cycle=2, start_ts=1000.0, end_ts=1100.0)
        readings = [
            _make_probe(0, 999.999, turn_cycle=2),
            _make_probe(1, 1000.0, turn_cycle=2),
            _make_probe(2, 1050.0, turn_cycle=2),
            _make_probe(3, 1100.0, turn_cycle=2),
            _make_probe(4, 1050.0, turn_cycle=1),
        ]
        part = self.svc.sample_partition(readings, window=window, microbatch_size=4)
        self.assertEqual(part.in_window_count, 2)
        self.assertEqual(part.dropped_out_of_window, 3)
        kept_seqs = [r.sample_seq for r in part.slices[0].active_readings()]
        self.assertEqual(kept_seqs, [1, 2])

    def test_canonical_order_invariant_under_permutation(self) -> None:
        readings = [
            _make_probe(3, 1030.0, depth=80),
            _make_probe(1, 1010.0, depth=15),
            _make_probe(2, 1020.0, depth=45),
            _make_probe(0, 1000.0, depth=15),
        ]
        ordered_a = self.svc.canonical_order(readings)
        ordered_b = self.svc.canonical_order(list(reversed(readings)))
        self.assertEqual(
            [r.canonical_key() for r in ordered_a],
            [r.canonical_key() for r in ordered_b],
        )

    def test_padded_slots_marked_invalid_mask(self) -> None:
        readings = [_make_probe(i, 1000.0 + i) for i in range(5)]
        part = self.svc.sample_partition(
            readings, microbatch_size=4, pad_to_size=8, poison_pad_value=-9999.0
        )
        self.assertEqual(len(part.slices), 2)
        self.assertEqual(part.slices[0].valid_slots, 4)
        self.assertEqual(part.slices[0].padded_slots, 4)
        self.assertEqual(part.slices[1].valid_slots, 1)
        self.assertEqual(part.slices[1].padded_slots, 7)
        for sl in part.slices:
            self.assertEqual(len(sl.readings), 8)
            masked = [r for r in sl.readings if not r.valid_mask]
            self.assertEqual(len(masked), sl.padded_slots)

    def test_multi_shard_partition_preserves_total_valid_samples(self) -> None:
        readings = [_make_probe(i, 1000.0 + i) for i in range(13)]
        part = self.svc.sample_partition(readings, microbatch_size=4, shard_count=3)
        total_active = sum(len(sl.active_readings()) for sl in part.slices)
        self.assertEqual(total_active, 13)
        shard_ids = {sl.shard_index for sl in part.slices}
        self.assertEqual(shard_ids, {0, 1, 2})

    def test_pad_slice_appends_explicit_empty_probe_slots(self) -> None:
        readings = [_make_probe(i, 1000.0 + i) for i in range(2)]
        part = self.svc.sample_partition(readings, microbatch_size=4)
        padded = self.svc.pad_slice(part.slices[0], target_slots=6, poison_value=float("nan"))
        self.assertEqual(padded.valid_slots, 2)
        self.assertEqual(padded.padded_slots, 4)
        self.assertEqual(len(padded.active_readings()), 2)

    def test_invalid_window_and_payload_raise_sampler_error(self) -> None:
        with self.assertRaises(SamplerError):
            TurnWindowSpec(turn_cycle=1, start_ts=200.0, end_ts=200.0)
        with self.assertRaises(SamplerError):
            self.svc.parse_readings([{"pile_id": "p1"}])
        with self.assertRaises(SamplerError):
            self.svc.sample_partition([], microbatch_size=0)


if __name__ == "__main__":
    unittest.main()
