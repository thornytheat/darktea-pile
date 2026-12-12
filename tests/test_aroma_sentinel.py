"""Unit tests for darktea_pile.aroma_sentinel."""

from __future__ import annotations

import unittest

from darktea_pile.aroma_sentinel.contracts import BurnGuardPolicy
from darktea_pile.aroma_sentinel.service import AromaSentinelService
from darktea_pile.cellar_store.contracts import CellarStoreError, RuleVersionRecord
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.service import FermentReduceService
from darktea_pile.heap_sampler.contracts import ProbeReading
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.moisture_accum.contracts import AccumStepResult
from darktea_pile.moisture_accum.service import MoistureAccumService


def _probe(seq: int, temp: float = 55.0, tb: float = 0.42) -> ProbeReading:
    return ProbeReading(
        cellar_room="room-north-01",
        pile_id="pile-qingzhuan-05",
        turn_cycle=1,
        layer_depth_cm=45,
        probe_id=f"pn-{seq:02d}",
        sample_seq=seq,
        timestamp_s=5000.0 + seq,
        core_temp_c=temp,
        leaf_moisture=0.28,
        polyphenol_pct=0.15,
        microbial_load=40_000.0,
        observed_theabrownin=tb,
        valid_mask=True,
    )


class TestAromaSentinel(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CellarStoreService(db_path=":memory:")
        self.sampler = HeapSamplerService()
        self.reducer = FermentReduceService()
        self.accum = MoistureAccumService(self.store, self.reducer)
        self.sentinel = AromaSentinelService(
            self.store, self.accum, policy=BurnGuardPolicy(warn_temp_c=64.0, burn_temp_c=68.0)
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_burn_pile_overheat_shard_is_quarantined_and_persisted(self) -> None:
        rule = self.store.get_active_rule_version()
        slices = self.sampler.sample_partition(
            [_probe(0, 56.0), _probe(1, 57.0), _probe(2, 72.5), _probe(3, 73.0)],
            microbatch_size=2,
        ).slices
        _, micros, _ = self.reducer.reduce_slices_with_rule(slices, rule)

        receipts, decisions, _ = self.sentinel.screen_and_commit_micros("batch-burn-01", micros)
        self.assertEqual(len(receipts), 1)
        actions = {d.action for d in decisions}
        self.assertEqual(actions, {"ALLOW", "QUARANTINE"})
        self.assertEqual(receipts[0].checkpoint.total_valid_samples, 2)
        self.assertEqual(len(self.store.list_quarantines("pile-qingzhuan-05")), 1)

    def test_elevated_temp_shard_is_downweighted_not_dropped(self) -> None:
        rule = self.store.get_active_rule_version()
        warm_slice = self.sampler.sample_partition([_probe(0, 65.5), _probe(1, 65.0)], microbatch_size=2).slices[0]
        _, micros, _ = self.reducer.reduce_slices_with_rule([warm_slice], rule)
        receipts, decisions, _ = self.sentinel.screen_and_commit_micros("batch-warm-01", micros)
        self.assertEqual(len(receipts), 1)
        self.assertEqual(decisions[0].action, "DOWNWEIGHT")
        self.assertAlmostEqual(decisions[0].weight_factor, 0.25, places=12)

    def test_drift_verdict_blocks_excessive_jump(self) -> None:
        step = AccumStepResult(
            pile_id="pile-qingzhuan-05",
            rule_version="v1.0.0",
            turn_cycle=1,
            effective_lr=0.08,
            raw_grad_norm=5.0,
            clipped_grad_norm=5.0,
            was_clipped=False,
            clipped_grad=(5.0, 0.0, 0.0, 0.0, 0.0),
            delta_weights=(-0.45, 0.0, 0.0, 0.0, 0.0),
            new_weights=(-0.45, 0.0, 0.0, 0.0, 0.0),
            delta_theabrownin=0.22,
            new_theabrownin_idx=0.47,
        )
        verdict = self.sentinel.evaluate_drift("batch-drift-99", step)
        self.assertEqual(verdict.status, "BLOCK")
        self.assertGreater(verdict.weight_drift_l2, 0.35)

    def test_late_assay_retraction_restores_exact_prior_checkpoint(self) -> None:
        rule = self.store.get_active_rule_version()
        s1 = self.sampler.sample_partition([_probe(0, 55.0), _probe(1, 56.0)], microbatch_size=2).slices
        s2 = self.sampler.sample_partition([_probe(2, 58.0, tb=0.65), _probe(3, 59.0, tb=0.68)], microbatch_size=2).slices

        _, m1, _ = self.reducer.reduce_slices_with_rule(s1, rule)
        r1, _, _ = self.sentinel.screen_and_commit_micros("b-good-1", m1)
        cp_after_first = r1[0].checkpoint

        _, m2, _ = self.reducer.reduce_slices_with_rule(
            s2, rule, weights_by_pile={"pile-qingzhuan-05": cp_after_first.weights_tuple()}
        )
        self.sentinel.screen_and_commit_micros("b-late-err", m2)

        retract = self.sentinel.retract_late_batch("b-late-err", reason="mislabelled_assay_sheet")
        cp_restored = self.store.get_checkpoint("pile-qingzhuan-05")
        assert cp_restored is not None
        self.assertEqual(retract.restored_digest, cp_after_first.state_digest)
        for a, b in zip(cp_restored.weights_tuple(), cp_after_first.weights_tuple()):
            self.assertAlmostEqual(a, b, places=13)
        self.assertAlmostEqual(cp_restored.theabrownin_idx, cp_after_first.theabrownin_idx, places=13)

    def test_double_retraction_is_rejected(self) -> None:
        rule = self.store.get_active_rule_version()
        _, m1, _ = self.reducer.reduce_slices_with_rule(
            self.sampler.sample_partition([_probe(0, 55.0)], microbatch_size=1).slices, rule
        )
        self.sentinel.screen_and_commit_micros("b-once", m1)
        self.sentinel.retract_late_batch("b-once")
        with self.assertRaises(CellarStoreError):
            self.sentinel.retract_late_batch("b-once")

    def test_rollback_isolates_stale_version_dirty_batches(self) -> None:
        v1 = self.store.get_active_rule_version()
        part = self.sampler.sample_partition([_probe(0, 55.0), _probe(1, 56.0)], microbatch_size=2)
        _, m_v1, _ = self.reducer.reduce_slices_with_rule(part.slices, v1)
        r1, _, _ = self.sentinel.screen_and_commit_micros("b-v1", m_v1)
        clean_digest = r1[0].checkpoint.state_digest

        v2 = self.store.register_rule_version(
            RuleVersionRecord(rule_version="v2.0.0", status="ACTIVE", temp_baseline_c=61.0), activate=True
        )
        _, m_v2_dirty, _ = self.reducer.reduce_slices_with_rule(part.slices, v2)
        rb = self.sentinel.rollback_version_and_isolate("v1.0.0", reason="v2_unstable", pending_micros=m_v2_dirty)
        self.assertIn("v2.0.0", rb.rolled_back_versions)
        self.assertEqual(rb.isolated_dirty_slices, 1)

        receipts, decisions, _ = self.sentinel.screen_and_commit_micros("b-v2-dirty-late", m_v2_dirty)
        self.assertEqual(receipts, [])
        self.assertEqual(decisions[0].action, "QUARANTINE")
        cp = self.store.get_checkpoint("pile-qingzhuan-05")
        assert cp is not None
        self.assertEqual(cp.state_digest, clean_digest)


if __name__ == "__main__":
    unittest.main()
