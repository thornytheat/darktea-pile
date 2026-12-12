"""Microbatch step alignment, L2 gradient clipping, and turn-cycle decay kernel."""

from __future__ import annotations

import hashlib
import json
import math

from darktea_pile.ferment_reduce.contracts import ReducedPileGradient

from .contracts import AccumStepResult, AccumulationSchedule, PileWeightState


def turn_cycle_learning_rate(schedule: AccumulationSchedule, turn_cycle: int) -> float:
    """Compute monotonically decaying step size by fermentation turn cycle."""
    cycle = max(0, int(turn_cycle))
    decayed = schedule.base_lr / (1.0 + schedule.decay_rate * cycle)
    return max(schedule.min_lr, decayed)


def clip_gradient_l2(
    grad: tuple[float, float, float, float, float],
    max_norm: float,
) -> tuple[tuple[float, float, float, float, float], float, float, bool]:
    """Clip 5-D gradient vector by exact L2 norm using fsum."""
    raw_norm = math.sqrt(math.fsum(g * g for g in grad))
    if max_norm <= 0.0 or raw_norm <= max_norm or raw_norm == 0.0:
        return grad, raw_norm, raw_norm, False
    scale = max_norm / raw_norm
    clipped = (
        grad[0] * scale,
        grad[1] * scale,
        grad[2] * scale,
        grad[3] * scale,
        grad[4] * scale,
    )
    clipped_norm = math.sqrt(math.fsum(g * g for g in clipped))
    return clipped, raw_norm, clipped_norm, True


def compute_pile_step(
    state: PileWeightState,
    reduced: ReducedPileGradient,
    schedule: AccumulationSchedule,
) -> AccumStepResult:
    """Compute deterministic parameter and theabrownin index update from reduced gradient."""
    lr = turn_cycle_learning_rate(schedule, reduced.turn_cycle)
    if reduced.valid_count <= 0:
        zeros = (0.0, 0.0, 0.0, 0.0, 0.0)
        return AccumStepResult(
            pile_id=state.pile_id,
            rule_version=schedule.rule_version,
            turn_cycle=reduced.turn_cycle,
            effective_lr=lr,
            raw_grad_norm=0.0,
            clipped_grad_norm=0.0,
            was_clipped=False,
            clipped_grad=zeros,
            delta_weights=zeros,
            new_weights=state.weights,
            delta_theabrownin=0.0,
            new_theabrownin_idx=state.theabrownin_idx,
        )

    clipped, raw_norm, clipped_norm, was_clipped = clip_gradient_l2(
        reduced.mean_grad, schedule.grad_clip_norm
    )
    delta_w = (
        -lr * clipped[0],
        -lr * clipped[1],
        -lr * clipped[2],
        -lr * clipped[3],
        -lr * clipped[4],
    )
    new_w = (
        math.fsum((state.weights[0], delta_w[0])),
        math.fsum((state.weights[1], delta_w[1])),
        math.fsum((state.weights[2], delta_w[2])),
        math.fsum((state.weights[3], delta_w[3])),
        math.fsum((state.weights[4], delta_w[4])),
    )
    raw_tb = state.theabrownin_idx + lr * (reduced.mean_observed_theabrownin - state.theabrownin_idx)
    clamped_tb = min(1.0, max(0.0, raw_tb))
    delta_tb = clamped_tb - state.theabrownin_idx

    return AccumStepResult(
        pile_id=state.pile_id,
        rule_version=schedule.rule_version,
        turn_cycle=reduced.turn_cycle,
        effective_lr=lr,
        raw_grad_norm=raw_norm,
        clipped_grad_norm=clipped_norm,
        was_clipped=was_clipped,
        clipped_grad=clipped,
        delta_weights=delta_w,
        new_weights=new_w,
        delta_theabrownin=delta_tb,
        new_theabrownin_idx=clamped_tb,
    )


def compute_batch_payload_hash(reduced: ReducedPileGradient) -> str:
    payload = {
        "pile_id": reduced.pile_id,
        "cellar_room": reduced.cellar_room,
        "turn_cycle": reduced.turn_cycle,
        "rule_version": reduced.rule_version,
        "valid_count": reduced.valid_count,
        "reduction_digest": reduced.reduction_digest,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:24]
