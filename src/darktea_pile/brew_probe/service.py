"""Audit reconciliation, 5-mode numerical equivalence replay, and O(N) linear benchmark service."""

from __future__ import annotations

import hashlib
import json
import math
import time
import tracemalloc
from typing import Sequence

from darktea_pile.aroma_sentinel.service import AromaSentinelService
from darktea_pile.cellar_store.contracts import RuleVersionRecord
from darktea_pile.cellar_store.service import CellarStoreService
from darktea_pile.ferment_reduce.service import FermentReduceService
from darktea_pile.heap_sampler.contracts import ProbeReading, TurnWindowSpec
from darktea_pile.heap_sampler.service import HeapSamplerService
from darktea_pile.moisture_accum.service import MoistureAccumService
from darktea_pile.polyphenol_norm.service import PolyphenolNormService

from .contracts import (
    EquivalenceReplayReport,
    LinearBenchReport,
    ModeEquivalenceRow,
    ReconcileAuditSummary,
)


def _max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


class BrewProbeService:
    """Verification, reconciliation, equivalence replay, and linear benchmark facade."""

    def __init__(
        self,
        store: CellarStoreService,
        sampler: HeapSamplerService | None = None,
        normalizer: PolyphenolNormService | None = None,
        reducer: FermentReduceService | None = None,
        accumulator: MoistureAccumService | None = None,
        sentinel: AromaSentinelService | None = None,
    ) -> None:
        self._store = store
        self._sampler = sampler or HeapSamplerService()
        self._normalizer = normalizer or PolyphenolNormService()
        self._reducer = reducer or FermentReduceService(self._normalizer)
        self._accumulator = accumulator or MoistureAccumService(self._store, self._reducer)
        self._sentinel = sentinel or AromaSentinelService(self._store, self._accumulator)

    def generate_workshop_readings(
        self,
        item_count: int = 48,
        turn_cycle: int = 1,
        pile_id: str = "pile-anhua-01",
        cellar_room: str = "room-east-01",
        base_ts: float = 1_700_000_000.0,
    ) -> list[ProbeReading]:
        depths = (15, 45, 80)
        readings: list[ProbeReading] = []
        for idx in range(item_count):
            depth = depths[idx % len(depths)]
            phase = (idx % 12) / 12.0
            core_temp = 52.5 + 7.2 * math.sin(phase * math.pi) + (depth / 80.0) * 1.4
            moisture = 0.24 + 0.08 * math.cos(phase * math.pi) + (idx % 5) * 0.004
            polyphenol = max(0.05, 0.19 - 0.04 * phase - (turn_cycle * 0.005))
            microbial = 18_000.0 + (idx * 2_750.0) % 160_000.0
            tb = min(0.92, max(0.12, 0.28 + 0.006 * (core_temp - 50.0) + 0.35 * (moisture - 0.20) + 0.18 * (0.22 - polyphenol)))
            readings.append(
                ProbeReading(
                    cellar_room, pile_id, turn_cycle, depth, f"probe-{depth}cm-{idx % 6:02d}",
                    idx, base_ts + idx * 15.0, round(core_temp, 6), round(moisture, 6),
                    round(polyphenol, 6), round(microbial, 3), round(tb, 6), True,
                )
            )
        return readings

    def audit_reconcile(self, pile_id: str) -> ReconcileAuditSummary:
        cp = self._store.get_checkpoint(pile_id)
        active = self._store.get_active_rule_version()
        batches = self._store.list_batches(pile_id=pile_id)
        quarantines = self._store.list_quarantines(pile_id=pile_id)
        retractions = self._store.list_retractions(pile_id=pile_id)
        if cp is None:
            digest = hashlib.sha256(f"empty:{pile_id}:{active.rule_version}".encode("utf-8")).hexdigest()[:24]
            return ReconcileAuditSummary(pile_id, active.rule_version, 0, len(retractions), len(quarantines), 0, 0.0, 0.0, True, "none", digest, 0, 0)

        retracted_ids = {r.batch_id for r in retractions}
        active_batches = [
            b
            for b in batches
            if b.rule_version == cp.rule_version and b.status in ("COMMITTED", "CORROBORATED")
        ]
        retracted_count = sum(1 for b in batches if b.batch_id in retracted_ids or b.status == "RETRACTED")
        pending_count = sum(1 for b in batches if b.status == "PENDING_REVIEW")
        corroborated_count = sum(1 for b in batches if b.status == "CORROBORATED")
        rebuilt_w = [math.fsum(b.delta_weights[dim] for b in active_batches) for dim in range(5)]
        rebuilt_tb = min(1.0, max(0.0, math.fsum([0.25] + [b.delta_theabrownin for b in active_batches])))

        max_w_drift = _max_abs_diff(rebuilt_w, cp.weights_tuple())
        tb_drift = abs(rebuilt_tb - cp.theabrownin_idx)
        balanced = max_w_drift <= 1e-11 and tb_drift <= 1e-11
        payload = {
            "pile_id": pile_id, "rule_version": cp.rule_version, "rebuilt_w": [round(v, 12) for v in rebuilt_w],
            "rebuilt_tb": round(rebuilt_tb, 12), "committed_batches": len(active_batches),
            "retracted_batches": retracted_count, "quarantined_shards": len(quarantines),
            "pending_review_batches": pending_count,
        }
        rec_digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]
        return ReconcileAuditSummary(
            pile_id, cp.rule_version, len(active_batches), retracted_count, len(quarantines),
            cp.revision, max_w_drift, tb_drift, balanced, cp.state_digest, rec_digest,
            pending_count, corroborated_count,
        )

    def _run_isolated_mode(
        self, mode: str, readings: list[ProbeReading], window: TurnWindowSpec,
        microbatch_size: int, shard_count: int = 1, pad_to_size: int | None = None, poison_value: float = -9999.0,
    ) -> tuple[int, int, tuple[float, ...], tuple[float, ...], float, str, str]:
        iso_store = CellarStoreService(db_path=":memory:")
        try:
            iso_red = FermentReduceService(PolyphenolNormService())
            iso_acc = MoistureAccumService(iso_store, iso_red)
            rule = iso_store.get_active_rule_version()
            part = self._sampler.sample_partition(readings, window, microbatch_size, pad_to_size, shard_count, poison_value)
            _, micros, report = iso_red.reduce_slices_with_rule(part.slices, rule)
            receipts = iso_acc.apply_microbatch_sequence(batch_id=f"replay-{mode}", micros=micros)
            reduced, cp = report.pile_gradients[0], receipts[0].checkpoint
            return len(part.slices), reduced.valid_count, reduced.mean_grad, cp.weights_tuple(), cp.theabrownin_idx, reduced.reduction_digest, cp.state_digest
        finally:
            iso_store.close()

    def _verify_version_swap_isolation(self, readings: list[ProbeReading], window: TurnWindowSpec) -> tuple[bool, int]:
        iso_store = CellarStoreService(db_path=":memory:")
        try:
            iso_red = FermentReduceService(PolyphenolNormService())
            iso_acc = MoistureAccumService(iso_store, iso_red)
            iso_sent = AromaSentinelService(iso_store, iso_acc)
            part = self._sampler.sample_partition(readings[:12], window=window, microbatch_size=6)
            v1 = iso_store.get_active_rule_version()
            _, micros_v1, _ = iso_red.reduce_slices_with_rule(part.slices, v1)
            iso_sent.screen_and_commit_micros("v1-clean", micros_v1)
            cp_before = iso_store.get_checkpoint(readings[0].pile_id)

            v2 = iso_store.register_rule_version(
                RuleVersionRecord(rule_version="v2.0.0", status="ACTIVE", temp_baseline_c=60.0, base_lr=0.15), activate=True
            )
            _, dirty_micros_v2, _ = iso_red.reduce_slices_with_rule(part.slices, v2)
            rb_report = iso_sent.rollback_version_and_isolate("v1.0.0", "drift_detected_in_v2", dirty_micros_v2)
            receipts_dirty, decisions_dirty, _ = iso_sent.screen_and_commit_micros("v2-late-dirty", dirty_micros_v2)
            cp_after = iso_store.get_checkpoint(readings[0].pile_id)
            isolated = (
                not receipts_dirty and all(d.action == "QUARANTINE" for d in decisions_dirty)
                and cp_before is not None and cp_after is not None
                and cp_before.state_digest == cp_after.state_digest
                and rb_report.isolated_dirty_slices == len(dirty_micros_v2)
            )
            return isolated, rb_report.isolated_dirty_slices
        finally:
            iso_store.close()

    def run_five_mode_replay(self, readings: list[ProbeReading] | None = None, tolerance: float = 1e-12) -> EquivalenceReplayReport:
        data = readings if readings is not None else self.generate_workshop_readings(item_count=36)
        window = TurnWindowSpec(data[0].turn_cycle, min(r.timestamp_s for r in data), max(r.timestamp_s for r in data) + 1.0)
        perm = sorted(range(len(data)), key=lambda i: hashlib.sha256(f"perm:{i}".encode("utf-8")).hexdigest())
        shuffled = [data[i] for i in perm]
        specs = [
            ("full_batch", data, len(data), 1, None, -9999.0),
            ("single_record", data, 1, 1, None, -9999.0),
            ("microbatch", data, 4, 1, None, -9999.0),
            ("shuffled_order", shuffled, 5, 1, None, -9999.0),
            ("padded_multi_shard", data, 6, 3, 8, float("nan")),
        ]
        runs = {name: self._run_isolated_mode(name, seq, window, mb, sh, pad, poi) for name, seq, mb, sh, pad, poi in specs}
        _, _, base_grad, base_w, base_tb, _, _ = runs["full_batch"]
        rows: list[ModeEquivalenceRow] = []
        max_drift = 0.0
        for name, *_ in specs:
            sl_cnt, val_cnt, m_grad, m_w, m_tb, r_dig, c_dig = runs[name]
            g_diff, w_diff, tb_diff = _max_abs_diff(m_grad, base_grad), _max_abs_diff(m_w, base_w), abs(m_tb - base_tb)
            max_drift = max(max_drift, g_diff, w_diff, tb_diff)
            rows.append(ModeEquivalenceRow(name, sl_cnt, val_cnt, g_diff, w_diff, tb_diff, r_dig, c_dig))
        version_isolated, dirty_cnt = self._verify_version_swap_isolation(data, window)
        return EquivalenceReplayReport("full_batch", len(data), max_drift, tolerance, max_drift <= tolerance, version_isolated, dirty_cnt, tuple(rows))

    def _run_bench_pass(self, items: int, batch_size: int) -> tuple[float, float, float]:
        data = self.generate_workshop_readings(item_count=items)
        window = TurnWindowSpec(1, data[0].timestamp_s, data[-1].timestamp_s + 1.0)
        iso_store = CellarStoreService(db_path=":memory:")
        iso_red = FermentReduceService(PolyphenolNormService())
        iso_acc = MoistureAccumService(iso_store, iso_red)
        rule = iso_store.get_active_rule_version()
        latencies_ms: list[float] = []
        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            for idx in range(0, len(data), batch_size):
                bt0 = time.perf_counter()
                part = self._sampler.sample_partition(data[idx : idx + batch_size], window=window, microbatch_size=batch_size)
                _, micros, _ = iso_red.reduce_slices_with_rule(part.slices, rule)
                iso_acc.apply_microbatch_sequence(f"bench-{items}-{idx}", micros)
                latencies_ms.append((time.perf_counter() - bt0) * 1000.0)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            iso_store.close()
        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, max(0, int(math.ceil(0.95 * len(latencies_ms))) - 1))
        return elapsed_ms, (latencies_ms[p95_idx] if latencies_ms else 0.0), peak_bytes / 1024.0

    def run_linear_benchmark(self, items: int = 1000, batch_size: int = 32) -> LinearBenchReport:
        safe_items, safe_bs = max(64, int(items)), max(1, int(batch_size))
        half_items = max(32, safe_items // 2)
        half_ms, _, half_mem_kb = self._run_bench_pass(half_items, safe_bs)
        full_ms, p95_ms, full_mem_kb = self._run_bench_pass(safe_items, safe_bs)
        throughput = safe_items / max(full_ms / 1000.0, 1e-6)
        time_ratio = full_ms / max(half_ms, 1e-6)
        mem_ratio = full_mem_kb / max(half_mem_kb, 1e-6)
        return LinearBenchReport(
            safe_items, safe_bs, round(full_ms, 3), round(throughput, 2), round(p95_ms, 4),
            round(full_mem_kb, 2), half_items, round(half_ms, 3), round(half_mem_kb, 2),
            round(time_ratio, 3), round(mem_ratio, 3), time_ratio <= 4.0 and mem_ratio <= 3.5,
        )
