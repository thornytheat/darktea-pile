"""Public service facade for drift gating, burn-pile quarantine, retraction, and rollback."""

from __future__ import annotations

import hashlib
import math
import threading
from typing import Iterable

from darktea_pile.cellar_store.contracts import (
    BATCH_STATUS_COMMITTED,
    BATCH_STATUS_CORROBORATED,
    BATCH_STATUS_PENDING_REVIEW,
    BatchLedgerEntry,
    CellarStoreError,
    DriftGateRecord,
    PileCheckpoint,
    QuarantineShardRecord,
    RetractionRecord,
    compute_checkpoint_digest,
)
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.contracts import MicroGradient, ReducedPileGradient
from darktea_pile.heap_sampler.contracts import ProbeReading
from darktea_pile.moisture_accum.contracts import AccumStepResult, PileUpdateReceipt
from darktea_pile.moisture_accum.pile_updater import compute_batch_payload_hash
from darktea_pile.moisture_accum.service import MoistureAccumService

from .burn_guard import apply_retraction_delta, evaluate_step_drift, screen_micro_shards
from .contracts import (
    BurnGuardPolicy,
    CorroborationReport,
    CorrectedTurn,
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
        # In-process per-batch locks make same-batch concurrent retries serialize so the
        # second caller observes the original adjudication instead of double-posting.
        self._batch_locks_guard = threading.Lock()
        self._batch_locks: dict[str, threading.RLock] = {}

    def _lock_for_batch(self, batch_id: str) -> threading.RLock:
        with self._batch_locks_guard:
            lock = self._batch_locks.get(batch_id)
            if lock is None:
                lock = threading.RLock()
                self._batch_locks[batch_id] = lock
            return lock

    @property
    def policy(self) -> BurnGuardPolicy:
        return self._policy

    def screen_and_commit_micros(
        self, batch_id: str, micros: Iterable[MicroGradient], held_warming_rate: float = 0.0,
    ) -> tuple[list[PileUpdateReceipt], list[QuarantineDecision], list[DriftVerdict]]:
        """Screen shards, then gate each pile step on its drift verdict before committing.

        A BLOCK verdict (when ``drift_gate_enabled``) holds the affected pile's step in
        PENDING_REVIEW: the pile checkpoint is never mutated, the exact intended delta is
        recorded in the ledger for later corroboration/retraction, and the verdict is
        persisted so retries read the same original adjudication.
        """
        with self._lock_for_batch(batch_id):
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

            # Per-pile sub-batches carry their own idempotent adjudication below; the lock
            # above guarantees concurrent retries of the same batch serialize onto it.
            if not kept:
                return [], decisions, []

            merged = self._accum._reducer.merge_micros(kept, shard_weights=shard_weights)  # noqa: SLF001
            receipts: list[PileUpdateReceipt] = []
            verdicts: list[DriftVerdict] = []
            for idx, reduced in enumerate(merged):
                sub_batch_id = batch_id if len(merged) == 1 else f"{batch_id}:{reduced.pile_id}:{idx}"
                receipt, verdict = self._gate_one_step(sub_batch_id, reduced, held_warming_rate)
                if verdict is not None:
                    verdicts.append(verdict)
                if receipt is not None:
                    receipts.append(receipt)
            return receipts, decisions, verdicts

    def _replay_verdict(self, batch_id: str) -> DriftVerdict | None:
        gate = self._store.get_drift_gate(batch_id)
        if gate is None:
            return None
        # A held or later-corroborated gate originated from a BLOCK drift adjudication;
        # retries must read that same original verdict rather than a lifecycle status.
        status = "BLOCK" if gate.status in (BATCH_STATUS_PENDING_REVIEW, BATCH_STATUS_CORROBORATED) else gate.status
        return DriftVerdict(
            pile_id=gate.pile_id,
            batch_id=batch_id,
            status=status,
            weight_drift_l2=gate.weight_drift_l2,
            theabrownin_jump=gate.theabrownin_jump,
            reason=gate.reason,
        )

    def _gate_one_step(
        self, batch_id: str, reduced: ReducedPileGradient, held_warming_rate: float = 0.0,
    ) -> tuple[PileUpdateReceipt | None, DriftVerdict | None]:
        """Preview, adjudicate, then either commit or hold a single pile step."""
        active_rule = self._store.get_active_rule_version()
        payload_hash = compute_batch_payload_hash(reduced)

        existing = self._store.get_batch(batch_id)
        if existing is not None:
            if existing.payload_hash != payload_hash:
                raise CellarStoreError(f"Batch {batch_id} already adjudicated with a different payload digest")
            if existing.status == BATCH_STATUS_PENDING_REVIEW:
                gate = self._store.get_drift_gate(batch_id)
                return None, self._replay_verdict(batch_id) if gate is not None else None
            cp = self._store.get_or_init_checkpoint(reduced.pile_id, reduced.cellar_room, active_rule.rule_version)
            return PileUpdateReceipt(batch_id, reduced.pile_id, active_rule.rule_version, existing.status, True, cp, None), \
                self._replay_verdict(batch_id)

        current_cp, step = self._accum.preview_reduced_gradient(reduced)
        verdict = evaluate_step_drift(batch_id, step, self._policy)
        max_temp = max((reduced.max_core_temp_c, 0.0))

        if self._policy.drift_gate_enabled and verdict.status == "BLOCK":
            # Hold the exact intended delta without touching the pile checkpoint.
            held = BatchLedgerEntry(
                batch_id, reduced.pile_id, reduced.cellar_room, active_rule.rule_version, reduced.turn_cycle,
                payload_hash, BATCH_STATUS_PENDING_REVIEW, reduced.valid_count,
                step.delta_weights, step.delta_theabrownin, current_cp.revision, True,
            )
            self._store.record_batch_idempotent(held)
            self._store.record_drift_gate(
                DriftGateRecord(
                    batch_id, reduced.pile_id, active_rule.rule_version, reduced.turn_cycle,
                    BATCH_STATUS_PENDING_REVIEW, verdict.weight_drift_l2, verdict.theabrownin_jump,
                    max_temp, verdict.reason, payload_hash, held_warming_rate,
                )
            )
            return None, verdict

        receipt = self._accum.apply_reduced_gradient(batch_id, reduced)
        self._store.record_drift_gate(
            DriftGateRecord(
                batch_id, reduced.pile_id, active_rule.rule_version, reduced.turn_cycle,
                verdict.status, verdict.weight_drift_l2, verdict.theabrownin_jump,
                max_temp, verdict.reason, payload_hash, held_warming_rate,
            )
        )
        return receipt, verdict

    def evaluate_drift(self, batch_id: str, step: AccumStepResult) -> DriftVerdict:
        return evaluate_step_drift(batch_id, step, self._policy)

    def list_pending_batches(self, pile_id: str | None = None) -> list[DriftGateRecord]:
        return self._store.list_drift_gates(pile_id=pile_id, status=BATCH_STATUS_PENDING_REVIEW)

    @staticmethod
    def _warming_rate_c_per_s(readings: Iterable[ProbeReading]) -> float:
        """Least-squares core-temperature slope (deg C per second) over valid readings."""
        pts = sorted(
            ((r.timestamp_s, r.core_temp_c) for r in readings if r.valid_mask),
            key=lambda p: p[0],
        )
        if len(pts) < 2:
            return 0.0
        n = len(pts)
        mean_t = sum(t for t, _ in pts) / n
        mean_x = sum(x for _, x in pts) / n
        denom = sum((t - mean_t) ** 2 for t, _ in pts)
        if denom <= 0.0:
            return 0.0
        cov = sum((t - mean_t) * (x - mean_x) for t, x in pts)
        return cov / denom

    def corroborate_pending_batch(
        self, batch_id: str, late_readings: Iterable[ProbeReading], reason: str = "late_independent_corroboration",
    ) -> CorroborationReport:
        """Adjudicate a held drift jump with a late independent reading set.

        When the late readings confirm faster warming than the held batch, the held trend
        is confirmed: the pending delta is promoted onto the checkpoint and every already
        committed turn-cycle result under the same rule version at/after the held cycle is
        re-applied on top, so the pile trend and the shift reconciliation stay balanced.
        """
        with self._lock_for_batch(batch_id):
            entry = self._store.get_batch(batch_id)
            gate = self._store.get_drift_gate(batch_id)
            if entry is None or gate is None or entry.status != BATCH_STATUS_PENDING_REVIEW:
                raise CellarStoreError(f"Batch {batch_id} is not a PENDING_REVIEW drift-held batch")

            late_list = [r for r in late_readings if r.valid_mask]
            if not late_list:
                raise CellarStoreError("corroboration requires at least one valid late independent reading")
            late_rate = self._warming_rate_c_per_s(late_list)
            held_rate = gate.warming_rate_c_per_s
            confirmed = (
                late_rate > self._policy.corroborate_min_warming_rate
                and late_rate > held_rate
            )

            if not confirmed:
                return CorroborationReport(
                    batch_id, entry.pile_id, entry.rule_version, False, entry.turn_cycle,
                    late_rate, held_rate, False, (), entry.checkpoint_revision,
                    self._digest_or_empty(entry.pile_id), reason="warming_not_corroborated:jump_remains_pending",
                )

            cp = self._store.get_checkpoint(entry.pile_id)
            revision_before = cp.revision if cp is not None else 0

            # Mark the held jump as confirmed before rebuilding the ledger view.
            self._store.promote_batch(batch_id, BATCH_STATUS_CORROBORATED, retractable=True)
            self._store.record_drift_gate(
                DriftGateRecord(
                    gate.batch_id, gate.pile_id, gate.rule_version, gate.turn_cycle,
                    BATCH_STATUS_CORROBORATED, gate.weight_drift_l2, gate.theabrownin_jump,
                    gate.max_core_temp_c, f"corroborated:{reason}", gate.payload_hash,
                    gate.warming_rate_c_per_s,
                )
            )

            # Identify every already-published turn under the same rule version at/after the
            # held cycle; those results must follow the now-confirmed trend.
            affected_ids = {
                b.batch_id
                for b in self._store.list_batches(pile_id=entry.pile_id)
                if b.rule_version == entry.rule_version
                and b.status == BATCH_STATUS_COMMITTED
                and b.turn_cycle >= entry.turn_cycle
                and b.batch_id != batch_id
            }

            # Rebuild the checkpoint in one pass from the initial baseline, replaying every
            # active ledger delta in canonical order. This is bit-identical to the fsum
            # reconstruction the shift reconciliation uses, so trend and ledger stay balanced.
            rebuilt_cp, ordered = self._rebuild_checkpoint_from_ledger(entry.pile_id, cp)
            corrected = tuple(
                CorrectedTurn(b.batch_id, b.turn_cycle, revision_before, rebuilt_cp.revision)
                for b in ordered
                if b.batch_id in affected_ids
            )

            return CorroborationReport(
                batch_id, entry.pile_id, entry.rule_version, True, entry.turn_cycle,
                late_rate, held_rate, True, corrected, rebuilt_cp.revision,
                rebuilt_cp.state_digest, reason=reason,
            )

    def _rebuild_checkpoint_from_ledger(
        self, pile_id: str, current_cp: PileCheckpoint | None
    ) -> tuple[PileCheckpoint, list[BatchLedgerEntry]]:
        """Reconstruct a pile checkpoint from baseline using all active ledger deltas."""
        all_ledger = self._store.list_batches(pile_id=pile_id)
        if current_cp is None:
            # The pile's first ever batch was held and only now gets confirmed: start from
            # the canonical initial baseline rather than a non-existent checkpoint.
            first = next(
                (b for b in all_ledger if b.status in (BATCH_STATUS_COMMITTED, BATCH_STATUS_CORROBORATED)),
                None,
            )
            if first is None:
                raise CellarStoreError(f"No active ledger entries to rebuild pile {pile_id}")
            baseline = self._store.get_or_init_checkpoint(pile_id, first.cellar_room, first.rule_version)
            current_cp = self._store.commit_checkpoint(baseline, expected_revision=0)

        active = [
            b
            for b in all_ledger
            if b.rule_version == current_cp.rule_version
            and b.status in (BATCH_STATUS_COMMITTED, BATCH_STATUS_CORROBORATED)
        ]
        active.sort(key=lambda b: (b.turn_cycle, b.batch_id))

        weights = [0.0, 0.0, 0.0, 0.0, 0.0]
        tb = 0.25
        total_samples = 0
        max_turn = 0
        for b in active:
            for i in range(5):
                weights[i] = math.fsum((weights[i], b.delta_weights[i]))
            tb = min(1.0, max(0.0, math.fsum((tb, b.delta_theabrownin))))
            total_samples += b.valid_count
            max_turn = max(max_turn, b.turn_cycle)

        digest = compute_checkpoint_digest(pile_id, current_cp.rule_version, tuple(weights), tb, total_samples)
        rebuilt = PileCheckpoint(
            pile_id, current_cp.cellar_room, current_cp.rule_version, current_cp.revision,
            len(active), max_turn, total_samples,
            weights[0], weights[1], weights[2], weights[3], weights[4], tb, digest,
        )
        saved = self._store.commit_checkpoint(rebuilt, expected_revision=current_cp.revision)
        return saved, active

    def _digest_or_empty(self, pile_id: str) -> str:
        cp = self._store.get_checkpoint(pile_id)
        return cp.state_digest if cp is not None else ""

    def retract_late_batch(self, batch_id: str, reason: str = "late_assay_correction") -> RetractionReceipt:
        with self._lock_for_batch(batch_id):
            entry = self._store.get_batch(batch_id)
            if entry is None:
                raise CellarStoreError(f"Cannot retract unknown batch_id={batch_id}")
            if not entry.retractable or entry.status != BATCH_STATUS_COMMITTED:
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
