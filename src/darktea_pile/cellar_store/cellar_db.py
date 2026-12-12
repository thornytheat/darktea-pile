"""SQLite WAL storage kernel for cellar rule versions, checkpoints, and batch ledgers."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from .contracts import (
    BatchLedgerEntry,
    CellarStoreError,
    DriftGateRecord,
    IdempotencyConflictError,
    OptimisticLockError,
    PileCheckpoint,
    QuarantineShardRecord,
    RetractionRecord,
    RuleVersionRecord,
)

SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS cellar_rule_versions (rule_version TEXT PRIMARY KEY, status TEXT NOT NULL,"
    " temp_baseline_c REAL NOT NULL, moisture_baseline REAL NOT NULL, polyphenol_baseline REAL NOT NULL,"
    " microbial_cap REAL NOT NULL, variance_floor REAL NOT NULL, grad_clip_norm REAL NOT NULL,"
    " base_lr REAL NOT NULL, decay_rate REAL NOT NULL, created_at_s REAL NOT NULL, notes TEXT NOT NULL DEFAULT '');"
    "CREATE TABLE IF NOT EXISTS pile_checkpoints (pile_id TEXT PRIMARY KEY, cellar_room TEXT NOT NULL,"
    " rule_version TEXT NOT NULL, revision INTEGER NOT NULL, step_count INTEGER NOT NULL, turn_cycle INTEGER NOT NULL,"
    " total_valid_samples INTEGER NOT NULL, temp_coeff REAL NOT NULL, moisture_coeff REAL NOT NULL,"
    " polyphenol_coeff REAL NOT NULL, microbial_coeff REAL NOT NULL, bias REAL NOT NULL,"
    " theabrownin_idx REAL NOT NULL, state_digest TEXT NOT NULL, updated_at_s REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS pile_version_snapshots (pile_id TEXT NOT NULL, rule_version TEXT NOT NULL,"
    " snapshot_json TEXT NOT NULL, saved_at_s REAL NOT NULL, PRIMARY KEY (pile_id, rule_version));"
    "CREATE TABLE IF NOT EXISTS ferment_batch_ledger (batch_id TEXT PRIMARY KEY, pile_id TEXT NOT NULL,"
    " cellar_room TEXT NOT NULL, rule_version TEXT NOT NULL, turn_cycle INTEGER NOT NULL, payload_hash TEXT NOT NULL,"
    " status TEXT NOT NULL, valid_count INTEGER NOT NULL, delta_weights_json TEXT NOT NULL,"
    " delta_theabrownin REAL NOT NULL, checkpoint_revision INTEGER NOT NULL, retractable INTEGER NOT NULL,"
    " created_at_s REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS quarantined_shards (quarantine_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL,"
    " pile_id TEXT NOT NULL, shard_id TEXT NOT NULL, rule_version TEXT NOT NULL, reason TEXT NOT NULL,"
    " severity REAL NOT NULL, weight_factor REAL NOT NULL, created_at_s REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS late_retractions (retraction_id TEXT PRIMARY KEY, batch_id TEXT NOT NULL UNIQUE,"
    " pile_id TEXT NOT NULL, reason TEXT NOT NULL, reversed_delta_json TEXT NOT NULL,"
    " reversed_theabrownin REAL NOT NULL, applied_revision INTEGER NOT NULL, created_at_s REAL NOT NULL);"
    "CREATE TABLE IF NOT EXISTS drift_gate_verdicts (batch_id TEXT PRIMARY KEY, pile_id TEXT NOT NULL,"
    " rule_version TEXT NOT NULL, turn_cycle INTEGER NOT NULL, status TEXT NOT NULL, weight_drift_l2 REAL NOT NULL,"
    " theabrownin_jump REAL NOT NULL, max_core_temp_c REAL NOT NULL, reason TEXT NOT NULL,"
    " payload_hash TEXT NOT NULL, warming_rate_c_per_s REAL NOT NULL DEFAULT 0.0, created_at_s REAL NOT NULL);"
)


class CellarDB:
    """Thread-safe SQLite WAL engine supporting disk and in-memory modes."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        cur = self._conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("PRAGMA synchronous = NORMAL;")
        cur.execute("PRAGMA journal_mode = MEMORY;" if db_path == ":memory:" else "PRAGMA journal_mode = WAL;")
        row = cur.fetchone()
        self._wal_mode = str(row[0]) if row else "unknown"
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            self._conn.commit()

    @property
    def journal_mode(self) -> str:
        return self._wal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def upsert_rule_version(self, record: RuleVersionRecord, activate: bool = True) -> RuleVersionRecord:
        now = record.created_at_s or time.time()
        status = "ACTIVE" if activate else record.status
        with self._lock:
            cur = self._conn.cursor()
            if activate:
                cur.execute("UPDATE cellar_rule_versions SET status='SUPERSEDED' WHERE status='ACTIVE' AND rule_version!=?", (record.rule_version,))
            cur.execute(
                "INSERT INTO cellar_rule_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(rule_version) DO UPDATE SET "
                "status=excluded.status, temp_baseline_c=excluded.temp_baseline_c, moisture_baseline=excluded.moisture_baseline, "
                "polyphenol_baseline=excluded.polyphenol_baseline, microbial_cap=excluded.microbial_cap, variance_floor=excluded.variance_floor, "
                "grad_clip_norm=excluded.grad_clip_norm, base_lr=excluded.base_lr, decay_rate=excluded.decay_rate, notes=excluded.notes",
                (record.rule_version, status, record.temp_baseline_c, record.moisture_baseline, record.polyphenol_baseline,
                 record.microbial_cap, record.variance_floor, record.grad_clip_norm, record.base_lr, record.decay_rate, now, record.notes),
            )
            self._conn.commit()
            return self.fetch_rule_version(record.rule_version)  # type: ignore[return-value]

    def fetch_rule_version(self, rule_version: str) -> RuleVersionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM cellar_rule_versions WHERE rule_version=?", (rule_version,)).fetchone()
            return RuleVersionRecord(**dict(row)) if row else None

    def fetch_active_rule_version(self) -> RuleVersionRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM cellar_rule_versions WHERE status='ACTIVE' ORDER BY created_at_s DESC LIMIT 1").fetchone()
            return RuleVersionRecord(**dict(row)) if row else None

    def list_rule_versions(self) -> list[RuleVersionRecord]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM cellar_rule_versions ORDER BY created_at_s ASC, rule_version ASC").fetchall()
            return [RuleVersionRecord(**dict(r)) for r in rows]

    def rollback_rule_version(self, target_version: str, reason: str = "") -> tuple[RuleVersionRecord, list[str], list[str]]:
        with self._lock:
            cur = self._conn.cursor()
            if self.fetch_rule_version(target_version) is None:
                raise CellarStoreError(f"Unknown rule version for rollback: {target_version}")
            rows = cur.execute("SELECT rule_version FROM cellar_rule_versions WHERE rule_version!=? AND status IN ('ACTIVE','SUPERSEDED')", (target_version,)).fetchall()
            rolled_back = [str(r["rule_version"]) for r in rows if str(r["rule_version"]) > target_version]
            if not rolled_back:
                active = self.fetch_active_rule_version()
                if active and active.rule_version != target_version:
                    rolled_back = [active.rule_version]
            note = f"rolled_back:{reason}" if reason else "rolled_back"
            for rv in rolled_back:
                cur.execute("UPDATE cellar_rule_versions SET status='ROLLED_BACK', notes=? WHERE rule_version=?", (note, rv))
            cur.execute("UPDATE cellar_rule_versions SET status='SUPERSEDED' WHERE status='ACTIVE' AND rule_version!=?", (target_version,))
            cur.execute("UPDATE cellar_rule_versions SET status='ACTIVE' WHERE rule_version=?", (target_version,))
            restored_piles: list[str] = []
            for snap in cur.execute("SELECT pile_id, snapshot_json FROM pile_version_snapshots WHERE rule_version=?", (target_version,)).fetchall():
                cp = PileCheckpoint(**json.loads(snap["snapshot_json"]))
                cur.execute(
                    "UPDATE pile_checkpoints SET rule_version=?, revision=revision+1, step_count=?, turn_cycle=?, total_valid_samples=?, "
                    "temp_coeff=?, moisture_coeff=?, polyphenol_coeff=?, microbial_coeff=?, bias=?, theabrownin_idx=?, state_digest=?, updated_at_s=? WHERE pile_id=?",
                    (cp.rule_version, cp.step_count, cp.turn_cycle, cp.total_valid_samples, cp.temp_coeff, cp.moisture_coeff,
                     cp.polyphenol_coeff, cp.microbial_coeff, cp.bias, cp.theabrownin_idx, cp.state_digest, time.time(), cp.pile_id),
                )
                restored_piles.append(cp.pile_id)
            self._conn.commit()
            active_now = self.fetch_rule_version(target_version)
            assert active_now is not None
            return active_now, rolled_back, restored_piles

    def fetch_checkpoint(self, pile_id: str) -> PileCheckpoint | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM pile_checkpoints WHERE pile_id=?", (pile_id,)).fetchone()
            return PileCheckpoint(**dict(row)) if row else None

    def list_checkpoints(self) -> list[PileCheckpoint]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM pile_checkpoints ORDER BY cellar_room ASC, pile_id ASC").fetchall()
            return [PileCheckpoint(**dict(r)) for r in rows]

    def save_checkpoint_optimistic(self, cp: PileCheckpoint, expected_revision: int | None) -> PileCheckpoint:
        now = cp.updated_at_s or time.time()
        with self._lock:
            cur = self._conn.cursor()
            existing = self.fetch_checkpoint(cp.pile_id)
            if existing is None:
                if expected_revision not in (None, 0):
                    raise OptimisticLockError(f"Pile {cp.pile_id} missing; expected revision {expected_revision}")
                next_rev = 1
                cur.execute(
                    "INSERT INTO pile_checkpoints VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (cp.pile_id, cp.cellar_room, cp.rule_version, next_rev, cp.step_count, cp.turn_cycle, cp.total_valid_samples,
                     cp.temp_coeff, cp.moisture_coeff, cp.polyphenol_coeff, cp.microbial_coeff, cp.bias, cp.theabrownin_idx, cp.state_digest, now),
                )
            else:
                if expected_revision is not None and existing.revision != expected_revision:
                    raise OptimisticLockError(f"Revision conflict on {cp.pile_id}: expected {expected_revision}, got {existing.revision}")
                next_rev = existing.revision + 1
                cur.execute(
                    "UPDATE pile_checkpoints SET cellar_room=?, rule_version=?, revision=?, step_count=?, turn_cycle=?, total_valid_samples=?, "
                    "temp_coeff=?, moisture_coeff=?, polyphenol_coeff=?, microbial_coeff=?, bias=?, theabrownin_idx=?, state_digest=?, updated_at_s=? WHERE pile_id=? AND revision=?",
                    (cp.cellar_room, cp.rule_version, next_rev, cp.step_count, cp.turn_cycle, cp.total_valid_samples, cp.temp_coeff,
                     cp.moisture_coeff, cp.polyphenol_coeff, cp.microbial_coeff, cp.bias, cp.theabrownin_idx, cp.state_digest, now, cp.pile_id, existing.revision),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Concurrent update conflict on {cp.pile_id}")
            saved = PileCheckpoint(**{**cp.to_dict(), "revision": next_rev, "updated_at_s": now})
            cur.execute(
                "INSERT INTO pile_version_snapshots VALUES (?,?,?,?) ON CONFLICT(pile_id, rule_version) DO UPDATE SET snapshot_json=excluded.snapshot_json, saved_at_s=excluded.saved_at_s",
                (saved.pile_id, saved.rule_version, json.dumps(saved.to_dict(), sort_keys=True), now),
            )
            self._conn.commit()
            return saved

    def record_batch_idempotent(self, entry: BatchLedgerEntry) -> tuple[BatchLedgerEntry, bool]:
        with self._lock:
            existing = self.fetch_batch(entry.batch_id)
            if existing is not None:
                if existing.payload_hash != entry.payload_hash:
                    raise IdempotencyConflictError(f"Batch {entry.batch_id} payload hash mismatch")
                return existing, False
            now = entry.created_at_s or time.time()
            self._conn.execute(
                "INSERT INTO ferment_batch_ledger VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (entry.batch_id, entry.pile_id, entry.cellar_room, entry.rule_version, entry.turn_cycle, entry.payload_hash,
                 entry.status, entry.valid_count, json.dumps(list(entry.delta_weights)), entry.delta_theabrownin,
                 entry.checkpoint_revision, 1 if entry.retractable else 0, now),
            )
            self._conn.commit()
            created = self.fetch_batch(entry.batch_id)
            assert created is not None
            return created, True

    def fetch_batch(self, batch_id: str) -> BatchLedgerEntry | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM ferment_batch_ledger WHERE batch_id=?", (batch_id,)).fetchone()
            return self._row_to_batch(row) if row else None

    def list_batches(self, pile_id: str | None = None) -> list[BatchLedgerEntry]:
        sql = "SELECT * FROM ferment_batch_ledger " + ("WHERE pile_id=? " if pile_id else "") + "ORDER BY created_at_s ASC, batch_id ASC"
        with self._lock:
            return [self._row_to_batch(r) for r in self._conn.execute(sql, (pile_id,) if pile_id else ()).fetchall()]

    def mark_batch_status(self, batch_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute("UPDATE ferment_batch_ledger SET status=?, retractable=0 WHERE batch_id=?", (status, batch_id))
            self._conn.commit()

    def promote_batch_status(self, batch_id: str, status: str, retractable: int) -> None:
        """Move a held ledger row to a new lifecycle state without clearing its retractable flag."""
        with self._lock:
            cur = self._conn.execute(
                "UPDATE ferment_batch_ledger SET status=?, retractable=? WHERE batch_id=?",
                (status, retractable, batch_id),
            )
            if cur.rowcount != 1:
                raise CellarStoreError(f"Cannot promote unknown batch_id={batch_id}")
            self._conn.commit()

    def record_drift_gate(self, rec: DriftGateRecord) -> DriftGateRecord:
        now = rec.created_at_s or time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO drift_gate_verdicts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"
                " ON CONFLICT(batch_id) DO NOTHING",
                (rec.batch_id, rec.pile_id, rec.rule_version, rec.turn_cycle, rec.status, rec.weight_drift_l2,
                 rec.theabrownin_jump, rec.max_core_temp_c, rec.reason, rec.payload_hash,
                 rec.warming_rate_c_per_s, now),
            )
            self._conn.commit()
            saved = self.fetch_drift_gate(rec.batch_id)
            assert saved is not None
            return saved

    def fetch_drift_gate(self, batch_id: str) -> DriftGateRecord | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM drift_gate_verdicts WHERE batch_id=?", (batch_id,)).fetchone()
            return DriftGateRecord(**dict(row)) if row else None

    def list_drift_gates(self, pile_id: str | None = None, status: str | None = None) -> list[DriftGateRecord]:
        clauses, params = [], []
        if pile_id is not None:
            clauses.append("pile_id=?")
            params.append(pile_id)
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        sql = "SELECT * FROM drift_gate_verdicts"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at_s ASC, batch_id ASC"
        with self._lock:
            return [DriftGateRecord(**dict(r)) for r in self._conn.execute(sql, tuple(params)).fetchall()]

    def record_quarantine(self, rec: QuarantineShardRecord) -> QuarantineShardRecord:
        now = rec.created_at_s or time.time()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO quarantined_shards VALUES (?,?,?,?,?,?,?,?,?)",
                (rec.quarantine_id, rec.batch_id, rec.pile_id, rec.shard_id, rec.rule_version, rec.reason, rec.severity, rec.weight_factor, now),
            )
            self._conn.commit()
            return QuarantineShardRecord(**{**rec.to_dict(), "created_at_s": now})

    def list_quarantines(self, pile_id: str | None = None) -> list[QuarantineShardRecord]:
        sql = "SELECT * FROM quarantined_shards " + ("WHERE pile_id=? " if pile_id else "") + "ORDER BY created_at_s ASC, quarantine_id ASC"
        with self._lock:
            return [QuarantineShardRecord(**dict(r)) for r in self._conn.execute(sql, (pile_id,) if pile_id else ()).fetchall()]

    def record_retraction(self, rec: RetractionRecord) -> RetractionRecord:
        now = rec.created_at_s or time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO late_retractions VALUES (?,?,?,?,?,?,?,?)",
                (rec.retraction_id, rec.batch_id, rec.pile_id, rec.reason, json.dumps(list(rec.reversed_delta)), rec.reversed_theabrownin, rec.applied_revision, now),
            )
            self._conn.commit()
            return RetractionRecord(rec.retraction_id, rec.batch_id, rec.pile_id, rec.reason, rec.reversed_delta, rec.reversed_theabrownin, rec.applied_revision, now)

    def list_retractions(self, pile_id: str | None = None) -> list[RetractionRecord]:
        sql = "SELECT * FROM late_retractions " + ("WHERE pile_id=? " if pile_id else "") + "ORDER BY created_at_s ASC"
        with self._lock:
            rows = self._conn.execute(sql, (pile_id,) if pile_id else ()).fetchall()
            return [
                RetractionRecord(str(r["retraction_id"]), str(r["batch_id"]), str(r["pile_id"]), str(r["reason"]),
                                 tuple(float(v) for v in json.loads(r["reversed_delta_json"])), float(r["reversed_theabrownin"]),  # type: ignore[arg-type]
                                 int(r["applied_revision"]), float(r["created_at_s"]))
                for r in rows
            ]

    @staticmethod
    def _row_to_batch(row: sqlite3.Row) -> BatchLedgerEntry:
        v = json.loads(row["delta_weights_json"])
        return BatchLedgerEntry(
            str(row["batch_id"]), str(row["pile_id"]), str(row["cellar_room"]), str(row["rule_version"]),
            int(row["turn_cycle"]), str(row["payload_hash"]), str(row["status"]), int(row["valid_count"]),
            (float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4])),
            float(row["delta_theabrownin"]), int(row["checkpoint_revision"]), bool(row["retractable"]), float(row["created_at_s"]),
        )
