"""Burn-pile shard screening, batch drift evaluation, and exact retraction delta kernel."""

from __future__ import annotations

import math
from typing import Iterable

from darktea_pile.ferment_reduce.contracts import MicroGradient
from darktea_pile.moisture_accum.contracts import AccumStepResult

from .contracts import BurnGuardPolicy, DriftVerdict, QuarantineDecision


def classify_shard_risk(
    mg: MicroGradient,
    active_rule_version: str,
    policy: BurnGuardPolicy,
) -> QuarantineDecision:
    """Classify a fermentation micro-gradient shard for version staleness or burn-pile risk."""
    if mg.rule_version != active_rule_version:
        return QuarantineDecision(
            slice_id=mg.slice_id,
            pile_id=mg.pile_id,
            rule_version=mg.rule_version,
            action="QUARANTINE",
            weight_factor=0.0,
            severity=1.0,
            reason=f"stale_rule_version:{mg.rule_version}!=active:{active_rule_version}",
        )
    if mg.max_core_temp_c >= policy.burn_temp_c:
        severity = min(1.0, (mg.max_core_temp_c - policy.burn_temp_c) / 15.0 + 0.7)
        return QuarantineDecision(
            slice_id=mg.slice_id,
            pile_id=mg.pile_id,
            rule_version=mg.rule_version,
            action="QUARANTINE",
            weight_factor=0.0,
            severity=round(severity, 6),
            reason=f"burn_pile_overheat:max_temp={mg.max_core_temp_c:.2f}C",
        )
    if mg.grad_l2_norm >= policy.severe_grad_norm:
        severity = min(1.0, mg.grad_l2_norm / (policy.severe_grad_norm * 2.0))
        return QuarantineDecision(
            slice_id=mg.slice_id,
            pile_id=mg.pile_id,
            rule_version=mg.rule_version,
            action="QUARANTINE",
            weight_factor=0.0,
            severity=round(severity, 6),
            reason=f"extreme_grad_norm:{mg.grad_l2_norm:.4f}",
        )
    if mg.max_core_temp_c >= policy.warn_temp_c:
        severity = round((mg.max_core_temp_c - policy.warn_temp_c) / 10.0 + 0.3, 6)
        return QuarantineDecision(
            slice_id=mg.slice_id,
            pile_id=mg.pile_id,
            rule_version=mg.rule_version,
            action="DOWNWEIGHT",
            weight_factor=policy.downweight_factor,
            severity=min(1.0, severity),
            reason=f"elevated_core_temp:{mg.max_core_temp_c:.2f}C",
        )
    return QuarantineDecision(
        slice_id=mg.slice_id,
        pile_id=mg.pile_id,
        rule_version=mg.rule_version,
        action="ALLOW",
        weight_factor=1.0,
        severity=0.0,
        reason="ok",
    )


def screen_micro_shards(
    micros: Iterable[MicroGradient],
    active_rule_version: str,
    policy: BurnGuardPolicy,
) -> tuple[list[MicroGradient], dict[str, float], list[QuarantineDecision]]:
    """Separate safe/downweighted shards from quarantined shards and build weight map."""
    kept: list[MicroGradient] = []
    shard_weights: dict[str, float] = {}
    decisions: list[QuarantineDecision] = []
    for mg in micros:
        dec = classify_shard_risk(mg, active_rule_version, policy)
        decisions.append(dec)
        if dec.action != "QUARANTINE":
            shard_weights[mg.slice_id] = dec.weight_factor
            kept.append(mg)
    return kept, shard_weights, decisions


def evaluate_step_drift(
    batch_id: str,
    step: AccumStepResult,
    policy: BurnGuardPolicy,
) -> DriftVerdict:
    """Evaluate L2 parameter drift and theabrownin conversion jump against policy thresholds."""
    weight_drift = math.sqrt(math.fsum(d * d for d in step.delta_weights))
    tb_jump = abs(step.delta_theabrownin)
    if weight_drift > policy.max_weight_drift_l2 or tb_jump > policy.max_theabrownin_jump:
        return DriftVerdict(
            pile_id=step.pile_id,
            batch_id=batch_id,
            status="BLOCK",
            weight_drift_l2=weight_drift,
            theabrownin_jump=tb_jump,
            reason=f"drift_exceeded:l2={weight_drift:.6f},tb_jump={tb_jump:.6f}",
        )
    if weight_drift > policy.max_weight_drift_l2 * 0.7 or tb_jump > policy.max_theabrownin_jump * 0.7:
        return DriftVerdict(
            pile_id=step.pile_id,
            batch_id=batch_id,
            status="WARN",
            weight_drift_l2=weight_drift,
            theabrownin_jump=tb_jump,
            reason="approaching_drift_threshold",
        )
    return DriftVerdict(
        pile_id=step.pile_id,
        batch_id=batch_id,
        status="PASS",
        weight_drift_l2=weight_drift,
        theabrownin_jump=tb_jump,
        reason="within_bounds",
    )


def apply_retraction_delta(
    current_weights: tuple[float, float, float, float, float],
    current_theabrownin: float,
    delta_weights: tuple[float, float, float, float, float],
    delta_theabrownin: float,
) -> tuple[tuple[float, float, float, float, float], float, tuple[float, float, float, float, float], float]:
    """Invert an earlier committed batch delta with extended-precision fsum."""
    rev_w = (-delta_weights[0], -delta_weights[1], -delta_weights[2], -delta_weights[3], -delta_weights[4])
    restored_w = (
        math.fsum((current_weights[0], rev_w[0])),
        math.fsum((current_weights[1], rev_w[1])),
        math.fsum((current_weights[2], rev_w[2])),
        math.fsum((current_weights[3], rev_w[3])),
        math.fsum((current_weights[4], rev_w[4])),
    )
    rev_tb = -delta_theabrownin
    restored_tb = min(1.0, max(0.0, math.fsum((current_theabrownin, rev_tb))))
    return restored_w, restored_tb, rev_w, rev_tb
