"""Public service facade for microbatch gradient accumulation and checkpoint commits."""

from __future__ import annotations

from typing import Iterable

from darktea_pile.cellar_store.contracts import (
    BatchLedgerEntry,
    IdempotencyConflictError,
    PileCheckpoint,
    VersionMismatchError,
    compute_checkpoint_digest,
)
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.contracts import MicroGradient, ReducedPileGradient
from darktea_pile.ferment_reduce.service import FermentReduceService

from .contracts import AccumStepResult, AccumulationSchedule, PileUpdateReceipt, PileWeightState
from .pile_updater import (
    clip_gradient_l2,
    compute_batch_payload_hash,
    compute_pile_step,
    turn_cycle_learning_rate,
)


class MoistureAccumService:
    """Commits version-checked, idempotent, clipped gradient steps into cellar_store."""

    def __init__(self, store: CellarStoreService, reducer: FermentReduceService | None = None) -> None:
        self._store = store
        self._reducer = reducer or FermentReduceService()

    def preview_step(
        self, state: PileWeightState, reduced: ReducedPileGradient, schedule: AccumulationSchedule
    ) -> AccumStepResult:
        if reduced.rule_version != schedule.rule_version:
            raise VersionMismatchError(f"Gradient rule_version={reduced.rule_version} != schedule {schedule.rule_version}")
        return compute_pile_step(state, reduced, schedule)

    def preview_reduced_gradient(self, reduced: ReducedPileGradient) -> tuple[PileCheckpoint, AccumStepResult]:
        """Compute the step a reduced gradient would produce without persisting anything."""
        active_rule = self._store.assert_rule_version_active(reduced.rule_version)
        current_cp = self._store.get_or_init_checkpoint(reduced.pile_id, reduced.cellar_room, active_rule.rule_version)
        step = compute_pile_step(
            PileWeightState.from_checkpoint(current_cp), reduced, AccumulationSchedule.from_rule(active_rule)
        )
        return current_cp, step

    def schedule_lr(self, schedule: AccumulationSchedule, turn_cycle: int) -> float:
        return turn_cycle_learning_rate(schedule, turn_cycle)

    def clip_grad(
        self, grad: tuple[float, float, float, float, float], max_norm: float
    ) -> tuple[tuple[float, float, float, float, float], float, float, bool]:
        return clip_gradient_l2(grad, max_norm)

    def apply_reduced_gradient(
        self, batch_id: str, reduced: ReducedPileGradient, expected_revision: int | None = None
    ) -> PileUpdateReceipt:
        active_rule = self._store.assert_rule_version_active(reduced.rule_version)
        payload_hash = compute_batch_payload_hash(reduced)
        existing_batch = self._store.get_batch(batch_id)
        if existing_batch is not None:
            if existing_batch.payload_hash != payload_hash:
                raise IdempotencyConflictError(f"Batch {batch_id} already committed with a different payload digest")
            cp = self._store.get_or_init_checkpoint(reduced.pile_id, reduced.cellar_room, active_rule.rule_version)
            return PileUpdateReceipt(batch_id, reduced.pile_id, active_rule.rule_version, existing_batch.status, True, cp, None)

        current_cp = self._store.get_or_init_checkpoint(reduced.pile_id, reduced.cellar_room, active_rule.rule_version)
        step = compute_pile_step(PileWeightState.from_checkpoint(current_cp), reduced, AccumulationSchedule.from_rule(active_rule))
        new_samples = current_cp.total_valid_samples + reduced.valid_count
        new_steps = current_cp.step_count + (1 if reduced.valid_count > 0 else 0)
        digest = compute_checkpoint_digest(reduced.pile_id, active_rule.rule_version, step.new_weights, step.new_theabrownin_idx, new_samples)
        next_cp = PileCheckpoint(
            reduced.pile_id, reduced.cellar_room, active_rule.rule_version, current_cp.revision, new_steps,
            max(current_cp.turn_cycle, reduced.turn_cycle), new_samples, step.new_weights[0], step.new_weights[1],
            step.new_weights[2], step.new_weights[3], step.new_weights[4], step.new_theabrownin_idx, digest,
        )
        lock_rev = current_cp.revision if expected_revision is None else expected_revision
        saved_cp = self._store.commit_checkpoint(next_cp, expected_revision=lock_rev)
        entry = BatchLedgerEntry(
            batch_id, reduced.pile_id, reduced.cellar_room, active_rule.rule_version, reduced.turn_cycle,
            payload_hash, "COMMITTED", reduced.valid_count, step.delta_weights, step.delta_theabrownin, saved_cp.revision, True,
        )
        self._store.record_batch_idempotent(entry)
        return PileUpdateReceipt(batch_id, reduced.pile_id, active_rule.rule_version, "COMMITTED", False, saved_cp, step)

    def apply_microbatch_sequence(
        self, batch_id: str, micros: Iterable[MicroGradient],
        shard_weights: dict[str, float] | None = None, expected_revision: int | None = None,
    ) -> list[PileUpdateReceipt]:
        micro_list = list(micros)
        if not micro_list:
            return []
        active_rule = self._store.get_active_rule_version()
        for mg in micro_list:
            if mg.rule_version != active_rule.rule_version:
                raise VersionMismatchError(f"MicroGradient {mg.slice_id} carries stale rule_version={mg.rule_version}; active={active_rule.rule_version}")
        merged = self._reducer.merge_micros(micro_list, shard_weights=shard_weights)
        return [
            self.apply_reduced_gradient(
                batch_id if len(merged) == 1 else f"{batch_id}:{reduced.pile_id}:{idx}",
                reduced,
                expected_revision=expected_revision if len(merged) == 1 else None,
            )
            for idx, reduced in enumerate(merged)
        ]
