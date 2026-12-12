"""Unit tests for darktea_pile.cellar_store."""

from __future__ import annotations

import os
import tempfile
import unittest

from darktea_pile.cellar_store.contracts import (
    BatchLedgerEntry,
    IdempotencyConflictError,
    OptimisticLockError,
    PileCheckpoint,
    QuarantineShardRecord,
    RuleVersionRecord,
    VersionMismatchError,
    compute_checkpoint_digest,
)
from darktea_pile.cellar_store.service import CellarStoreService


class TestCellarStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = CellarStoreService(db_path=":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_disk_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "cellar.sqlite3")
            disk_store = CellarStoreService(db_path=db_file)
            try:
                self.assertEqual(disk_store.journal_mode.lower(), "wal")
                self.assertEqual(disk_store.get_active_rule_version().rule_version, "v1.0.0")
            finally:
                disk_store.close()

    def test_optimistic_lock_increments_and_blocks_stale_revision(self) -> None:
        cp0 = self.store.get_or_init_checkpoint("pile-01", "room-a")
        saved1 = self.store.commit_checkpoint(cp0, expected_revision=0)
        self.assertEqual(saved1.revision, 1)
        with self.assertRaises(OptimisticLockError):
            self.store.commit_checkpoint(saved1, expected_revision=0)
        saved2 = self.store.commit_checkpoint(saved1, expected_revision=1)
        self.assertEqual(saved2.revision, 2)

    def test_idempotent_batch_ledger_and_conflict_guard(self) -> None:
        entry = BatchLedgerEntry(
            batch_id="batch-001",
            pile_id="pile-01",
            cellar_room="room-a",
            rule_version="v1.0.0",
            turn_cycle=1,
            payload_hash="hash-aaa",
            status="COMMITTED",
            valid_count=8,
            delta_weights=(0.01, 0.0, 0.0, 0.0, 0.0),
            delta_theabrownin=0.02,
            checkpoint_revision=1,
        )
        saved, created = self.store.record_batch_idempotent(entry)
        self.assertTrue(created)
        replay, created2 = self.store.record_batch_idempotent(entry)
        self.assertFalse(created2)
        self.assertEqual(saved.batch_id, replay.batch_id)

        conflicting = BatchLedgerEntry(
            batch_id="batch-001",
            pile_id="pile-01",
            cellar_room="room-a",
            rule_version="v1.0.0",
            turn_cycle=1,
            payload_hash="hash-bbb",
            status="COMMITTED",
            valid_count=8,
            delta_weights=(0.02, 0.0, 0.0, 0.0, 0.0),
            delta_theabrownin=0.03,
            checkpoint_revision=2,
        )
        with self.assertRaises(IdempotencyConflictError):
            self.store.record_batch_idempotent(conflicting)

    def test_rule_version_lifecycle_and_rollback_restores_snapshot(self) -> None:
        w1 = (0.05, 0.01, -0.02, 0.0, 0.1)
        cp_v1 = PileCheckpoint(
            pile_id="pile-02",
            cellar_room="room-b",
            rule_version="v1.0.0",
            revision=0,
            step_count=1,
            turn_cycle=1,
            total_valid_samples=12,
            temp_coeff=w1[0],
            moisture_coeff=w1[1],
            polyphenol_coeff=w1[2],
            microbial_coeff=w1[3],
            bias=w1[4],
            theabrownin_idx=0.33,
            state_digest=compute_checkpoint_digest("pile-02", "v1.0.0", w1, 0.33, 12),
        )
        saved_v1 = self.store.commit_checkpoint(cp_v1, expected_revision=0)

        self.store.register_rule_version(
            RuleVersionRecord(rule_version="v2.0.0", status="ACTIVE", base_lr=0.2), activate=True
        )
        w2 = (0.99, 0.99, 0.99, 0.99, 0.99)
        cp_v2 = PileCheckpoint(
            pile_id="pile-02",
            cellar_room="room-b",
            rule_version="v2.0.0",
            revision=saved_v1.revision,
            step_count=2,
            turn_cycle=2,
            total_valid_samples=20,
            temp_coeff=w2[0],
            moisture_coeff=w2[1],
            polyphenol_coeff=w2[2],
            microbial_coeff=w2[3],
            bias=w2[4],
            theabrownin_idx=0.88,
            state_digest=compute_checkpoint_digest("pile-02", "v2.0.0", w2, 0.88, 20),
        )
        self.store.commit_checkpoint(cp_v2, expected_revision=saved_v1.revision)

        active, rolled_back, restored = self.store.rollback_rule_version("v1.0.0", reason="bad_v2")
        self.assertEqual(active.rule_version, "v1.0.0")
        self.assertEqual(rolled_back, ["v2.0.0"])
        self.assertIn("pile-02", restored)
        v2_rec = self.store.get_rule_version("v2.0.0")
        assert v2_rec is not None
        self.assertEqual(v2_rec.status, "ROLLED_BACK")
        cp_now = self.store.get_checkpoint("pile-02")
        assert cp_now is not None
        self.assertEqual(cp_now.rule_version, "v1.0.0")
        self.assertAlmostEqual(cp_now.theabrownin_idx, 0.33, places=12)

    def test_assert_rule_version_active_rejects_superseded_or_unknown(self) -> None:
        self.store.register_rule_version(
            RuleVersionRecord(rule_version="v1.5.0", status="ACTIVE"), activate=True
        )
        with self.assertRaises(VersionMismatchError):
            self.store.assert_rule_version_active("v1.0.0")
        with self.assertRaises(VersionMismatchError):
            self.store.assert_rule_version_active("v9.9.9")

    def test_quarantine_shard_persistence_and_filtering(self) -> None:
        rec = QuarantineShardRecord(
            quarantine_id="q-001",
            batch_id="b-10",
            pile_id="pile-03",
            shard_id="slice-1",
            rule_version="v1.0.0",
            reason="burn_pile_overheat",
            severity=0.9,
            weight_factor=0.0,
        )
        self.store.record_quarantine(rec)
        all_q = self.store.list_quarantines()
        pile_q = self.store.list_quarantines("pile-03")
        other_q = self.store.list_quarantines("pile-99")
        self.assertEqual(len(all_q), 1)
        self.assertEqual(len(pile_q), 1)
        self.assertEqual(len(other_q), 0)


if __name__ == "__main__":
    unittest.main()
