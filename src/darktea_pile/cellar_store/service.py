"""Public service facade for cellar rule versions, pile checkpoints, and batch ledgers."""

from __future__ import annotations

from .cellar_db import CellarDB
from .contracts import (
    BatchLedgerEntry,
    CellarStoreError,
    DriftGateRecord,
    PileCheckpoint,
    QuarantineShardRecord,
    RetractionRecord,
    RuleVersionRecord,
    VersionMismatchError,
    compute_checkpoint_digest,
)


class CellarStoreService:
    """Facade shielding callers from SQLite WAL details."""

    def __init__(self, db_path: str = ":memory:", bootstrap_default_rule: bool = True) -> None:
        self._db = CellarDB(db_path=db_path)
        if bootstrap_default_rule and self._db.fetch_active_rule_version() is None:
            self.register_rule_version(
                RuleVersionRecord("v1.0.0", "ACTIVE", notes="initial Anhua dark-tea baseline"), activate=True
            )

    @property
    def journal_mode(self) -> str:
        return self._db.journal_mode

    def close(self) -> None:
        self._db.close()

    def register_rule_version(self, record: RuleVersionRecord, activate: bool = True) -> RuleVersionRecord:
        return self._db.upsert_rule_version(record, activate=activate)

    def get_active_rule_version(self) -> RuleVersionRecord:
        active = self._db.fetch_active_rule_version()
        if active is None:
            raise CellarStoreError("No ACTIVE rule version configured in cellar store")
        return active

    def get_rule_version(self, rule_version: str) -> RuleVersionRecord | None:
        return self._db.fetch_rule_version(rule_version)

    def list_rule_versions(self) -> list[RuleVersionRecord]:
        return self._db.list_rule_versions()

    def assert_rule_version_active(self, rule_version: str) -> RuleVersionRecord:
        active = self.get_active_rule_version()
        if rule_version != active.rule_version:
            rec = self._db.fetch_rule_version(rule_version)
            raise VersionMismatchError(
                f"Batch rule_version={rule_version} ({rec.status if rec else 'UNKNOWN'}) rejected; active={active.rule_version}"
            )
        return active

    def rollback_rule_version(self, target_version: str, reason: str = "") -> tuple[RuleVersionRecord, list[str], list[str]]:
        return self._db.rollback_rule_version(target_version=target_version, reason=reason)

    def get_or_init_checkpoint(self, pile_id: str, cellar_room: str, rule_version: str | None = None) -> PileCheckpoint:
        existing = self._db.fetch_checkpoint(pile_id)
        if existing is not None:
            return existing
        rv = rule_version or self.get_active_rule_version().rule_version
        digest = compute_checkpoint_digest(pile_id, rv, (0.0, 0.0, 0.0, 0.0, 0.0), 0.25, 0)
        return PileCheckpoint(pile_id, cellar_room, rv, 0, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, digest)

    def get_checkpoint(self, pile_id: str) -> PileCheckpoint | None:
        return self._db.fetch_checkpoint(pile_id)

    def list_checkpoints(self) -> list[PileCheckpoint]:
        return self._db.list_checkpoints()

    def commit_checkpoint(self, checkpoint: PileCheckpoint, expected_revision: int | None) -> PileCheckpoint:
        return self._db.save_checkpoint_optimistic(checkpoint, expected_revision=expected_revision)

    def record_batch_idempotent(self, entry: BatchLedgerEntry) -> tuple[BatchLedgerEntry, bool]:
        return self._db.record_batch_idempotent(entry)

    def get_batch(self, batch_id: str) -> BatchLedgerEntry | None:
        return self._db.fetch_batch(batch_id)

    def list_batches(self, pile_id: str | None = None) -> list[BatchLedgerEntry]:
        return self._db.list_batches(pile_id=pile_id)

    def mark_batch_retracted(self, batch_id: str) -> None:
        self._db.mark_batch_status(batch_id, "RETRACTED")

    def promote_batch(self, batch_id: str, status: str, retractable: bool = True) -> None:
        self._db.promote_batch_status(batch_id, status, 1 if retractable else 0)

    def record_drift_gate(self, rec: DriftGateRecord) -> DriftGateRecord:
        return self._db.record_drift_gate(rec)

    def get_drift_gate(self, batch_id: str) -> DriftGateRecord | None:
        return self._db.fetch_drift_gate(batch_id)

    def list_drift_gates(self, pile_id: str | None = None, status: str | None = None) -> list[DriftGateRecord]:
        return self._db.list_drift_gates(pile_id=pile_id, status=status)

    def record_quarantine(self, rec: QuarantineShardRecord) -> QuarantineShardRecord:
        return self._db.record_quarantine(rec)

    def list_quarantines(self, pile_id: str | None = None) -> list[QuarantineShardRecord]:
        return self._db.list_quarantines(pile_id=pile_id)

    def record_retraction(self, rec: RetractionRecord) -> RetractionRecord:
        return self._db.record_retraction(rec)

    def list_retractions(self, pile_id: str | None = None) -> list[RetractionRecord]:
        return self._db.list_retractions(pile_id=pile_id)
