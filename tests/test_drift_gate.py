"""Unit tests for drift gating, pending review, late corroboration, and retroactive correction."""

from __future__ import annotations

import threading
import unittest

from darktea_pile.aroma_sentinel.contracts import BurnGuardPolicy
from darktea_pile.aroma_sentinel.service import AromaSentinelService
from darktea_pile.cellar_store.contracts import CellarStoreError
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.service import FermentReduceService
from darktea_pile.heap_sampler.contracts import ProbeReading
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.moisture_accum.service import MoistureAccumService
from darktea_pile.brew_probe.service import BrewProbeService

PILE = "pile-gate-01"
ROOM = "room-gate-01"


def _probe(seq: int, temp: float, tb: float, turn_cycle: int = 1, ts: float | None = None) -> ProbeReading:
    return ProbeReading(
        cellar_room=ROOM,
        pile_id=PILE,
        turn_cycle=turn_cycle,
        layer_depth_cm=45,
        probe_id=f"pg-{seq:02d}",
        sample_seq=seq,
        timestamp_s=ts if ts is not None else 7000.0 + seq * 10.0,
        core_temp_c=temp,
        leaf_moisture=0.28,
        polyphenol_pct=0.15,
        microbial_load=40_000.0,
        observed_theabrownin=tb,
        valid_mask=True,
    )


class TestDriftGateAndCorroboration(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CellarStoreService(db_path=":memory:")
        self.sampler = HeapSamplerService()
        self.reducer = FermentReduceService()
        self.accum = MoistureAccumService(self.store, self.reducer)
        # A tight theabrownin-jump threshold makes a genuine conversion jump trip the gate.
        self.sentinel = AromaSentinelService(
            self.store, self.accum, BurnGuardPolicy(max_theabrownin_jump=0.02)
        )
        self.probe = BrewProbeService(
            self.store, self.sampler, self.reducer._norm_service, self.reducer, self.accum, self.sentinel
        )
        self.rule = self.store.get_active_rule_version()

    def tearDown(self) -> None:
        self.store.close()

    def _commit(self, batch_id: str, readings, held_rate: float = 0.0):
        slices = self.sampler.sample_partition(readings, microbatch_size=len(readings)).slices
        weights = {PILE: cp.weights_tuple()} if (cp := self.store.get_checkpoint(PILE)) else None
        _, micros, _ = self.reducer.reduce_slices_with_rule(slices, self.rule, weights_by_pile=weights)
        return self.sentinel.screen_and_commit_micros(batch_id, micros, held_warming_rate=held_rate)

    def test_blocked_jump_holds_pending_and_freezes_checkpoint(self) -> None:
        receipts, _, verdicts = self._commit(
            "b-base", [_probe(0, 55.0, 0.30), _probe(1, 55.4, 0.31)], held_rate=0.04
        )
        self.assertEqual(verdicts[0].status, "PASS")
        cp_before = self.store.get_checkpoint(PILE)
        assert cp_before is not None

        jump = [_probe(2, 60.0, 0.95, turn_cycle=2), _probe(3, 60.6, 0.97, turn_cycle=2)]
        held_rate = self.sentinel._warming_rate_c_per_s(jump)
        receipts_jump, _, verdicts_jump = self._commit("b-jump", jump, held_rate=held_rate)

        self.assertEqual(verdicts_jump[0].status, "BLOCK")
        self.assertEqual(receipts_jump, [])
        cp_frozen = self.store.get_checkpoint(PILE)
        assert cp_frozen is not None
        self.assertEqual(cp_frozen.revision, cp_before.revision)
        self.assertEqual(cp_frozen.theabrownin_idx, cp_before.theabrownin_idx)

        entry = self.store.get_batch("b-jump")
        assert entry is not None
        self.assertEqual(entry.status, "PENDING_REVIEW")
        gate = self.store.get_drift_gate("b-jump")
        assert gate is not None
        self.assertEqual(gate.status, "PENDING_REVIEW")
        self.assertEqual(gate.warming_rate_c_per_s, held_rate)

        # Reconciliation must treat the held jump as not-yet-posted and stay balanced.
        audit = self.probe.audit_reconcile(PILE)
        self.assertTrue(audit.balanced)
        self.assertEqual(audit.pending_review_batches, 1)
        self.assertEqual(audit.committed_batches, 1)

    def test_concurrent_retries_do_not_double_post_and_read_original_verdict(self) -> None:
        jump = [_probe(0, 60.0, 0.95, turn_cycle=1), _probe(1, 60.5, 0.97, turn_cycle=1)]
        slices = self.sampler.sample_partition(jump, microbatch_size=2).slices
        _, micros, _ = self.reducer.reduce_slices_with_rule(slices, self.rule)
        outcomes: list[tuple[int, str]] = []

        def fire() -> None:
            receipts, _, verdicts = self.sentinel.screen_and_commit_micros(
                "b-concurrent", micros, held_warming_rate=0.05
            )
            outcomes.append((len(receipts), verdicts[0].status))

        threads = [threading.Thread(target=fire) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertTrue(all(status == "BLOCK" for _, status in outcomes))
        self.assertTrue(all(count == 0 for count, _ in outcomes))
        rows = [b for b in self.store.list_batches(PILE) if b.batch_id == "b-concurrent"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].status, "PENDING_REVIEW")
        self.assertIsNone(self.store.get_checkpoint(PILE))

    def test_later_turns_continue_on_confirmed_trend_while_jump_pending(self) -> None:
        self._commit("b-base", [_probe(0, 55.0, 0.30), _probe(1, 55.4, 0.31)], held_rate=0.04)
        cp_base = self.store.get_checkpoint(PILE)
        jump = [_probe(2, 60.0, 0.95, turn_cycle=2), _probe(3, 60.6, 0.97, turn_cycle=2)]
        self._commit("b-jump", jump, held_rate=self.sentinel._warming_rate_c_per_s(jump))

        # A benign later turn still commits against the frozen, already-confirmed trend.
        receipts_later, _, verdicts_later = self._commit(
            "b-after", [_probe(4, 56.0, 0.33, turn_cycle=3), _probe(5, 56.2, 0.34, turn_cycle=3)], held_rate=0.02
        )
        self.assertEqual(verdicts_later[0].status, "PASS")
        self.assertEqual(len(receipts_later), 1)
        cp_after = self.store.get_checkpoint(PILE)
        assert cp_base is not None and cp_after is not None
        self.assertEqual(cp_after.revision, cp_base.revision + 1)

    def test_corroboration_promotes_and_retroactively_corrects_later_turns(self) -> None:
        self._commit("b-base", [_probe(0, 55.0, 0.30), _probe(1, 55.4, 0.31)], held_rate=0.04)
        jump = [_probe(2, 60.0, 0.95, turn_cycle=2), _probe(3, 60.6, 0.97, turn_cycle=2)]
        held_rate = self.sentinel._warming_rate_c_per_s(jump)
        self._commit("b-jump", jump, held_rate=held_rate)
        self._commit(
            "b-after", [_probe(4, 56.0, 0.33, turn_cycle=3), _probe(5, 56.2, 0.34, turn_cycle=3)], held_rate=0.02
        )

        # Late independent readings warm faster than the held batch -> confirm the trend.
        late = [
            _probe(10, 58.0, 0.90, turn_cycle=2, ts=20_000.0),
            _probe(11, 64.0, 0.92, turn_cycle=2, ts=20_060.0),
        ]
        report = self.sentinel.corroborate_pending_batch("b-jump", late)

        self.assertTrue(report.confirmed)
        self.assertTrue(report.promoted)
        self.assertGreater(report.late_warming_rate_c_per_s, report.held_warming_rate_c_per_s)
        corrected_ids = {c.batch_id for c in report.corrected_turns}
        self.assertIn("b-after", corrected_ids)
        self.assertEqual(self.store.get_batch("b-jump").status, "CORROBORATED")

        audit = self.probe.audit_reconcile(PILE)
        self.assertTrue(audit.balanced)
        self.assertEqual(audit.max_weight_drift, 0.0)
        self.assertEqual(audit.theabrownin_drift, 0.0)
        self.assertEqual(audit.pending_review_batches, 0)
        self.assertEqual(audit.corroborated_batches, 1)
        self.assertEqual(audit.committed_batches, 3)

    def test_non_corroborating_late_reading_keeps_batch_pending(self) -> None:
        jump = [_probe(0, 60.0, 0.95, turn_cycle=4), _probe(1, 60.5, 0.97, turn_cycle=4)]
        self._commit("b-jump2", jump, held_rate=0.5)
        cooling = [
            _probe(8, 60.0, 0.50, turn_cycle=4, ts=30_000.0),
            _probe(9, 58.0, 0.49, turn_cycle=4, ts=30_060.0),
        ]
        report = self.sentinel.corroborate_pending_batch("b-jump2", cooling)
        self.assertFalse(report.confirmed)
        self.assertEqual(self.store.get_batch("b-jump2").status, "PENDING_REVIEW")

    def test_corroborating_unknown_or_committed_batch_is_rejected(self) -> None:
        with self.assertRaises(CellarStoreError):
            self.sentinel.corroborate_pending_batch("missing", [_probe(0, 60.0, 0.5)])

    def test_pending_batch_is_retractable_only_after_corroboration(self) -> None:
        jump = [_probe(0, 60.0, 0.95, turn_cycle=1), _probe(1, 60.5, 0.97, turn_cycle=1)]
        self._commit("b-hold", jump, held_rate=0.1)
        # A PENDING_REVIEW row never touched the checkpoint, so it cannot be retracted.
        with self.assertRaises(CellarStoreError):
            self.sentinel.retract_late_batch("b-hold")


if __name__ == "__main__":
    unittest.main()
