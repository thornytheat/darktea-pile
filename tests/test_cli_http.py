"""Integration tests for CLI commands and standard-library HTTP API."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from darktea_pile.aroma_sentinel.contracts import BurnGuardPolicy
from darktea_pile.cellar_store.contracts import RuleVersionRecord
from darktea_pile.cli import main as cli_main
from darktea_pile.http_api import DarkTeaApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_valid_diagnostics_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "demo")
        self.assertEqual(data["active_version"], "v1.0.0")
        self.assertTrue(data["five_mode_equivalent"])
        self.assertGreaterEqual(data["quarantine_count"], 1)
        self.assertTrue(data["reconcile"]["balanced"])

    def test_cli_bench_outputs_linear_scaling_metrics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["bench", "--items", "200", "--batch-size", "25"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "bench")
        self.assertEqual(data["items"], 200)
        self.assertGreater(data["throughput_items_per_s"], 0.0)
        self.assertGreater(data["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_verifies_five_mode_and_rollback_isolation(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["fault-replay"])
        self.assertEqual(code, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["command"], "fault-replay")
        self.assertTrue(data["all_modes_equivalent"])
        self.assertTrue(data["version_swap_isolated"])
        self.assertLessEqual(data["max_observed_drift"], 1e-12)

    def test_http_dispatch_batch_state_and_audit_flow(self) -> None:
        app = DarkTeaApp(db_path=":memory:")
        try:
            st_h, h_body = app.dispatch("GET", "/healthz")
            self.assertEqual(st_h, 200)
            self.assertEqual(h_body["status"], "ok")

            st_r, r_body = app.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            paths = {item["path"] for item in r_body["routes"]}
            self.assertIn("/api/piles/batches", paths)
            self.assertIn("/api/piles/state", paths)
            self.assertIn("/api/piles/versions/rollback", paths)
            self.assertIn("/api/piles/audit", paths)

            readings = [r.to_dict() for r in app.probe.generate_workshop_readings(item_count=10)]
            req = json.dumps({"batch_id": "http-b1", "microbatch_size": 5, "readings": readings}).encode("utf-8")
            st_b, b_body = app.dispatch("POST", "/api/piles/batches", req)
            self.assertEqual(st_b, 200)
            self.assertEqual(len(b_body["receipts"]), 1)

            st_s, s_body = app.dispatch("GET", "/api/piles/state?pile_id=pile-anhua-01")
            self.assertEqual(st_s, 200)
            self.assertEqual(s_body["checkpoint"]["total_valid_samples"], 10)

            st_a, a_body = app.dispatch(
                "POST",
                "/api/piles/audit",
                json.dumps({"mode": "reconcile", "pile_id": "pile-anhua-01"}).encode("utf-8"),
            )
            self.assertEqual(st_a, 200)
            self.assertTrue(a_body["audit"]["balanced"])
        finally:
            app.close()

    def test_http_dispatch_version_rollback_quarantines_stale_batch(self) -> None:
        app = DarkTeaApp(db_path=":memory:")
        try:
            app.store.register_rule_version(
                RuleVersionRecord(rule_version="v2.0.0", status="ACTIVE", temp_baseline_c=59.0),
                activate=True,
            )
            st_rb, rb_body = app.dispatch(
                "POST",
                "/api/piles/versions/rollback",
                json.dumps({"target_version": "v1.0.0", "reason": "revert_temp_curve"}).encode("utf-8"),
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb_body["target_version"], "v1.0.0")
            self.assertIn("v2.0.0", rb_body["rolled_back_versions"])

            readings = [r.to_dict() for r in app.probe.generate_workshop_readings(item_count=4)]
            stale_req = json.dumps(
                {"batch_id": "http-stale-v2", "rule_version": "v2.0.0", "readings": readings}
            ).encode("utf-8")
            st_stale, stale_body = app.dispatch("POST", "/api/piles/batches", stale_req)
            self.assertEqual(st_stale, 200)
            self.assertEqual(stale_body["receipts"], [])
            self.assertEqual(stale_body["decisions"][0]["action"], "QUARANTINE")
        finally:
            app.close()

    def test_http_drift_gate_hold_and_late_corroboration_flow(self) -> None:
        app = DarkTeaApp(db_path=":memory:")
        try:
            app.sentinel._policy = BurnGuardPolicy(max_theabrownin_jump=0.02)

            def reading(seq: int, temp: float, tb: float, turn_cycle: int, ts: float) -> dict:
                return {
                    "cellar_room": "room-east-01", "pile_id": "pile-anhua-01", "turn_cycle": turn_cycle,
                    "layer_depth_cm": 45, "probe_id": f"h-{seq:02d}", "sample_seq": seq, "timestamp_s": ts,
                    "core_temp_c": temp, "leaf_moisture": 0.28, "polyphenol_pct": 0.15,
                    "microbial_load": 40000.0, "observed_theabrownin": tb, "valid_mask": True,
                }

            jump = [reading(0, 60.0, 0.95, 2, 1000.0), reading(1, 60.5, 0.97, 2, 1010.0)]
            st, body = app.dispatch(
                "POST", "/api/piles/batches",
                json.dumps({"batch_id": "http-jump", "microbatch_size": 2, "readings": jump}).encode("utf-8"),
            )
            self.assertEqual(st, 200)
            self.assertEqual(body["held_pending_review"], 1)
            self.assertEqual(body["verdicts"][0]["status"], "BLOCK")
            self.assertEqual(body["receipts"], [])

            st_p, pending_body = app.dispatch("GET", "/api/piles/pending?pile_id=pile-anhua-01")
            self.assertEqual(st_p, 200)
            self.assertEqual([g["batch_id"] for g in pending_body["pending"]], ["http-jump"])

            # Replaying the same batch must return the same original adjudication, no double post.
            st_r, replay_body = app.dispatch(
                "POST", "/api/piles/batches",
                json.dumps({"batch_id": "http-jump", "microbatch_size": 2, "readings": jump}).encode("utf-8"),
            )
            self.assertEqual(st_r, 200)
            self.assertEqual(replay_body["verdicts"][0]["status"], "BLOCK")

            late = [reading(2, 58.0, 0.9, 2, 5000.0), reading(3, 64.0, 0.92, 2, 5060.0)]
            st_c, corr_body = app.dispatch(
                "POST", "/api/piles/corroborate",
                json.dumps({"batch_id": "http-jump", "late_readings": late}).encode("utf-8"),
            )
            self.assertEqual(st_c, 200)
            self.assertTrue(corr_body["report"]["confirmed"])
            self.assertTrue(corr_body["report"]["promoted"])
            self.assertEqual(app.store.get_batch("http-jump").status, "CORROBORATED")
            self.assertTrue(corr_body["reconcile"]["balanced"])
            self.assertEqual(corr_body["reconcile"]["pending_review_batches"], 0)
        finally:
            app.close()

    def test_real_port_threading_http_server_smoke(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3.0) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
                self.assertEqual(payload["active_version"], "v1.0.0")
        finally:
            server.shutdown()
            server.server_close()
            app.close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
