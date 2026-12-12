"""Public service facade for drift gating, burn-pile quarantine, retraction, and rollback."""

from __future__ import annotations

import hashlib
from typing import Iterable

from darktea_pile.cellar_store.contracts import (
    CellarStoreError,
    PileCheckpoint,
    QuarantineShardRecord,
    RetractionRecord,
    compute_checkpoint_digest,
)
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.contracts import MicroGradient
from darktea_pile.moisture_accum.contracts import AccumStepResult, PileUpdateReceipt
from darktea_pile.moisture_accum.service import MoistureAccumService

from .burn_guard import apply_retraction_delta, evaluate_step_drift, screen_micro_shards
from .contracts import (
    BurnGuardPolicy,
    DriftVerdict,
    QuarantineDecision,
    RetractionReceipt,
    RollbackIsolationReport,
)


class AromaSentinelService:
    """Enforces fermentation safety gates, quarantine persistence, retractions, and rollbacks."""

    def __init__(
        self,
        store: CellarStoreService,
        accumulator: MoistureAccumService | None = None,
        policy: BurnGuardPolicy | None = None,
    ) -> None:
        self._store = store
        self._accum = accumulator or MoistureAccumService(store)
        self._policy = policy or BurnGuardPolicy()

    @property
    def policy(self) -> BurnGuardPolicy:
        return self._policy

    def screen_and_commit_micros(
        self, batch_id: str, micros: Iterable[MicroGradient],
    ) -> tuple[list[PileUpdateReceipt], list[QuarantineDecision], list[DriftVerdict]]:
        active_rule = self._store.get_active_rule_version()
        kept, shard_weights, decisions = screen_micro_shards(micros, active_rule.rule_version, self._policy)
        for dec in decisions:
            if dec.action in ("QUARANTINE", "DOWNWEIGHT"):
                qid = hashlib.sha256(f"{batch_id}:{dec.slice_id}:{dec.reason}".encode("utf-8")).hexdigest()[:16]
                self._store.record_quarantine(
                    QuarantineShardRecord(
                        qid, batch_id, dec.pile_id, dec.slice_id, dec.rule_version,
                        dec.reason, dec.severity, dec.weight_factor,
                    )
                )
        if not kept:
            return [], decisions, []
        receipts = self._accum.apply_microbatch_sequence(batch_id, kept, shard_weights=shard_weights)
        verdicts = [
            evaluate_step_drift(rec.batch_id, rec.step_result, self._policy)
            for rec in receipts if rec.step_result is not None
        ]
        return receipts, decisions, verdicts

    def evaluate_drift(self, batch_id: str, step: AccumStepResult) -> DriftVerdict:
        return evaluate_step_drift(batch_id, step, self._policy)

    def retract_late_batch(self, batch_id: str, reason: str = "late_assay_correction") -> RetractionReceipt:
        entry = self._store.get_batch(batch_id)
        if entry is None:
            raise CellarStoreError(f"Cannot retract unknown batch_id={batch_id}")
        if not entry.retractable or entry.status != "COMMITTED":
            raise CellarStoreError(f"Batch {batch_id} is not retractable (status={entry.status})")
        cp = self._store.get_checkpoint(entry.pile_id)
        if cp is None:
            raise CellarStoreError(f"Missing checkpoint for pile {entry.pile_id}")
        restored_w, restored_tb, rev_w, rev_tb = apply_retraction_delta(
            cp.weights_tuple(), cp.theabrownin_idx, entry.delta_weights, entry.delta_theabrownin
        )
        new_samples, new_steps = max(0, cp.total_valid_samples - entry.valid_count), max(0, cp.step_count - 1)
        digest = compute_checkpoint_digest(cp.pile_id, cp.rule_version, restored_w, restored_tb, new_samples)
        updated_cp = PileCheckpoint(
            cp.pile_id, cp.cellar_room, cp.rule_version, cp.revision, new_steps, cp.turn_cycle, new_samples,
            restored_w[0], restored_w[1], restored_w[2], restored_w[3], restored_w[4], restored_tb, digest,
        )
        saved_cp = self._store.commit_checkpoint(updated_cp, expected_revision=cp.revision)
        self._store.mark_batch_retracted(batch_id)
        retraction_id = hashlib.sha256(f"retract:{batch_id}:{saved_cp.revision}".encode("utf-8")).hexdigest()[:16]
        self._store.record_retraction(
            RetractionRecord(retraction_id, batch_id, cp.pile_id, reason, rev_w, rev_tb, saved_cp.revision)
        )
        return RetractionReceipt(retraction_id, batch_id, cp.pile_id, saved_cp.revision, rev_w, rev_tb, saved_cp.state_digest)

    def rollback_version_and_isolate(
        self, target_version: str, reason: str = "operator_rollback", pending_micros: Iterable[MicroGradient] = (),
    ) -> RollbackIsolationReport:
        active, rolled_back, restored_piles = self._store.rollback_rule_version(target_version, reason=reason)
        isolated = 0
        for mg in pending_micros:
            if mg.rule_version != active.rule_version:
                isolated += 1
                qid = hashlib.sha256(f"rb:{target_version}:{mg.slice_id}".encode("utf-8")).hexdigest()[:16]
                self._store.record_quarantine(
                    QuarantineShardRecord(
                        qid, f"rollback-isolate:{target_version}", mg.pile_id, mg.slice_id,
                        mg.rule_version, f"post_rollback_stale_version:{mg.rule_version}", 1.0, 0.0,
                    )
                )
        return RollbackIsolationReport(active.rule_version, tuple(rolled_back), tuple(restored_piles), isolated, reason)
