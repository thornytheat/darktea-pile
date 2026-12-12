"""CLI entrypoint for dark tea pile fermentation alignment: demo, bench, fault-replay, serve."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Sequence

from .cellar_store.contracts import RuleVersionRecord
from .heap_sampler.contracts import ProbeReading, TurnWindowSpec
from .http_api import DarkTeaApp, create_http_server


def run_demo(db_path: str = ":memory:") -> dict[str, Any]:
    """Execute full dark-tea fermentation workshop pipeline and emit structured JSON diagnostics."""
    app = DarkTeaApp(db_path=db_path)
    try:
        readings = app.probe.generate_workshop_readings(
            item_count=32, turn_cycle=1, pile_id="pile-anhua-01", cellar_room="room-east-01"
        )
        # Inject one burn-pile overheat slice and one late assay batch to exercise full safety pipeline
        burn_reading = ProbeReading(
            cellar_room="room-east-01",
            pile_id="pile-anhua-01",
            turn_cycle=1,
            layer_depth_cm=45,
            probe_id="probe-burn-99",
            sample_seq=999,
            timestamp_s=readings[-1].timestamp_s + 5.0,
            core_temp_c=71.8,
            leaf_moisture=0.22,
            polyphenol_pct=0.14,
            microbial_load=250_000.0,
            observed_theabrownin=0.61,
            valid_mask=True,
        )
        window = TurnWindowSpec(
            turn_cycle=1,
            start_ts=readings[0].timestamp_s,
            end_ts=burn_reading.timestamp_s + 10.0,
        )
        rule = app.store.get_active_rule_version()

        part_main = app.sampler.sample_partition(
            readings[:24], window=window, microbatch_size=8, pad_to_size=10
        )
        _, micros_main, _ = app.reducer.reduce_slices_with_rule(part_main.slices, rule)
        receipts_main, decisions_main, verdicts_main = app.sentinel.screen_and_commit_micros(
            "demo-batch-001", micros_main
        )

        part_burn = app.sampler.sample_partition(
            [burn_reading], window=window, microbatch_size=4
        )
        _, micros_burn, _ = app.reducer.reduce_slices_with_rule(part_burn.slices, rule)
        _, decisions_burn, _ = app.sentinel.screen_and_commit_micros(
            "demo-batch-burn", micros_burn
        )

        # Register v2 then rollback to v1 to verify version propagation
        app.store.register_rule_version(
            RuleVersionRecord(rule_version="v1.1.0", status="ACTIVE", temp_baseline_c=57.0),
            activate=True,
        )
        rb_report = app.sentinel.rollback_version_and_isolate("v1.0.0", reason="demo_baseline_restore")
        audit = app.probe.audit_reconcile("pile-anhua-01")
        replay = app.probe.run_five_mode_replay(readings[:24])

        return {
            "command": "demo",
            "active_version": app.store.get_active_rule_version().rule_version,
            "wal_mode": app.store.journal_mode,
            "committed_receipts": len(receipts_main),
            "batch_drift_max_l2": max((v.weight_drift_l2 for v in verdicts_main), default=0.0),
            "quarantine_count": len(app.store.list_quarantines("pile-anhua-01")),
            "burn_decisions": [d.to_dict() for d in decisions_burn],
            "rollback": rb_report.to_dict(),
            "reconcile": audit.to_dict(),
            "five_mode_max_drift": replay.max_observed_drift,
            "five_mode_equivalent": replay.all_modes_equivalent,
            "decisions_main_count": len(decisions_main),
        }
    finally:
        app.close()


def run_bench(items: int = 1000, batch_size: int = 32) -> dict[str, Any]:
    """Run O(N) linear scaling benchmark and emit structured JSON diagnostics."""
    app = DarkTeaApp(db_path=":memory:")
    try:
        report = app.probe.run_linear_benchmark(items=items, batch_size=batch_size)
        out = report.to_dict()
        out["command"] = "bench"
        return out
    finally:
        app.close()


def run_fault_replay() -> dict[str, Any]:
    """Run 5-mode numerical equivalence replay plus version-swap dirty-batch isolation."""
    app = DarkTeaApp(db_path=":memory:")
    try:
        report = app.probe.run_five_mode_replay()
        out = report.to_dict()
        out["command"] = "fault-replay"
        return out
    finally:
        app.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="darktea_pile",
        description="Dark tea pile fermentation numerical alignment CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="Run end-to-end fermentation workshop demo")
    p_demo.add_argument("--db-path", default=":memory:", help="SQLite DB path or :memory:")

    p_bench = sub.add_parser("bench", help="Run O(N) throughput and memory benchmark")
    p_bench.add_argument("--items", type=int, default=1000, help="Number of probe readings")
    p_bench.add_argument("--batch-size", type=int, default=32, help="Microbatch size")

    sub.add_parser("fault-replay", help="Verify 5-mode equivalence and version-swap isolation")

    p_serve = sub.add_parser("serve", help="Start stdlib HTTP API server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Bind host")
    p_serve.add_argument("--port", type=int, default=18603, help="Bind port")
    p_serve.add_argument(
        "--db-path",
        default=os.environ.get("DARKTEA_DB_PATH", ":memory:"),
        help="SQLite DB path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        print(json.dumps(run_demo(db_path=args.db_path), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(items=args.items, batch_size=args.batch_size), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        print(json.dumps(run_fault_replay(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "serve":
        app = DarkTeaApp(db_path=args.db_path)
        server, _ = create_http_server(host=args.host, port=args.port, app=app)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
