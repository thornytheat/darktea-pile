"""Standard-library ThreadingHTTPServer API for dark tea pile fermentation alignment."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any
from urllib.parse import parse_qs, urlparse

from .aroma_sentinel.service import AromaSentinelService
from .brew_probe.service import BrewProbeService
from .cellar_store.contracts import (
    CellarStoreError,
    IdempotencyConflictError,
    OptimisticLockError,
    RuleVersionRecord,
    VersionMismatchError,
)
from .cellar_store.service import CellarStoreService
from .ferment_reduce.service import FermentReduceService
from .heap_sampler.contracts import SamplerError, TurnWindowSpec
from .heap_sampler.service import HeapSamplerService
from .moisture_accum.service import MoistureAccumService
from .polyphenol_norm.service import PolyphenolNormService

REGISTERED_ROUTES = (
    {"method": "GET", "path": "/healthz", "summary": "Liveness and SQLite WAL status"},
    {"method": "GET", "path": "/routes", "summary": "Registered HTTP API routes"},
    {"method": "POST", "path": "/api/piles/batches", "summary": "Ingest fermentation microbatch"},
    {"method": "GET", "path": "/api/piles/state", "summary": "Inspect pile checkpoints and version"},
    {"method": "POST", "path": "/api/piles/versions/rollback", "summary": "Rollback rule version"},
    {"method": "POST", "path": "/api/piles/audit", "summary": "Run reconcile audit or 5-mode replay"},
    {"method": "GET", "path": "/api/piles/pending", "summary": "List drift-held PENDING_REVIEW batches"},
    {"method": "POST", "path": "/api/piles/corroborate", "summary": "Corroborate a held drift jump with a late independent reading"},
)


class DarkTeaApp:
    """In-process application router combining all seven fermentation domain facades."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.store = CellarStoreService(db_path=db_path)
        self.sampler = HeapSamplerService()
        self.normalizer = PolyphenolNormService()
        self.reducer = FermentReduceService(self.normalizer)
        self.accumulator = MoistureAccumService(self.store, self.reducer)
        self.sentinel = AromaSentinelService(self.store, self.accumulator)
        self.probe = BrewProbeService(
            self.store,
            self.sampler,
            self.normalizer,
            self.reducer,
            self.accumulator,
            self.sentinel,
        )

    def close(self) -> None:
        self.store.close()

    def dispatch(self, method: str, raw_path: str, body: bytes = b"") -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper = method.upper()

        try:
            if upper == "GET" and path == "/healthz":
                active = self.store.get_active_rule_version()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "active_version": active.rule_version,
                    "wal_mode": self.store.journal_mode,
                    "piles_tracked": len(self.store.list_checkpoints()),
                }

            if upper == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}

            if upper == "GET" and path == "/api/piles/state":
                pile_id = query.get("pile_id", [None])[0]
                active = self.store.get_active_rule_version()
                if pile_id:
                    cp = self.store.get_checkpoint(pile_id)
                    if cp is None:
                        return HTTPStatus.NOT_FOUND, {"error": f"Unknown pile_id={pile_id}"}
                    return HTTPStatus.OK, {
                        "active_version": active.rule_version,
                        "checkpoint": cp.to_dict(),
                        "quarantines": [q.to_dict() for q in self.store.list_quarantines(pile_id)],
                    }
                return HTTPStatus.OK, {
                    "active_version": active.rule_version,
                    "versions": [v.to_dict() for v in self.store.list_rule_versions()],
                    "checkpoints": [cp.to_dict() for cp in self.store.list_checkpoints()],
                    "quarantine_count": len(self.store.list_quarantines()),
                }

            if upper == "POST" and path == "/api/piles/batches":
                payload = self._decode_json(body)
                return self._handle_post_batch(payload)

            if upper == "POST" and path == "/api/piles/versions/rollback":
                payload = self._decode_json(body)
                return self._handle_rollback(payload)

            if upper == "POST" and path == "/api/piles/audit":
                payload = self._decode_json(body)
                return self._handle_audit(payload)

            if upper == "GET" and path == "/api/piles/pending":
                pile_id = query.get("pile_id", [None])[0]
                pending = self.sentinel.list_pending_batches(pile_id=pile_id)
                return HTTPStatus.OK, {"pending": [g.to_dict() for g in pending]}

            if upper == "POST" and path == "/api/piles/corroborate":
                payload = self._decode_json(body)
                return self._handle_corroborate(payload)

            return HTTPStatus.NOT_FOUND, {"error": f"Route not found: {upper} {path}"}
        except (SamplerError, json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}
        except (IdempotencyConflictError, OptimisticLockError, VersionMismatchError) as exc:
            return HTTPStatus.CONFLICT, {"error": str(exc)}
        except CellarStoreError as exc:
            return HTTPStatus.BAD_REQUEST, {"error": str(exc)}

    def _decode_json(self, body: bytes) -> dict[str, Any]:
        if not body:
            return {}
        data = json.loads(body.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def _handle_post_batch(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        raw_readings = payload.get("readings")
        if not isinstance(raw_readings, list) or not raw_readings:
            raise ValueError("readings must be a non-empty list")

        readings = self.sampler.parse_readings(raw_readings)
        window = None
        if "window" in payload and payload["window"] is not None:
            w = payload["window"]
            window = TurnWindowSpec(
                turn_cycle=int(w["turn_cycle"]),
                start_ts=float(w["start_ts"]),
                end_ts=float(w["end_ts"]),
            )
        microbatch_size = int(payload.get("microbatch_size", 8))
        pad_to_size = payload.get("pad_to_size")
        shard_count = int(payload.get("shard_count", 1))

        req_ver = payload.get("rule_version")
        if req_ver:
            rule_rec = self.store.get_rule_version(str(req_ver))
            if rule_rec is None:
                rule_rec = RuleVersionRecord(rule_version=str(req_ver), status="UNKNOWN")
        else:
            rule_rec = self.store.get_active_rule_version()

        partition = self.sampler.sample_partition(
            readings=readings,
            window=window,
            microbatch_size=microbatch_size,
            pad_to_size=int(pad_to_size) if pad_to_size is not None else None,
            shard_count=shard_count,
        )
        weights_map = {
            cp.pile_id: cp.weights_tuple() for cp in self.store.list_checkpoints()
        }
        _, micros, _ = self.reducer.reduce_slices_with_rule(
            partition.slices, rule_rec, weights_by_pile=weights_map
        )
        held_warming_rate = self.sentinel._warming_rate_c_per_s(readings)  # noqa: SLF001
        receipts, decisions, verdicts = self.sentinel.screen_and_commit_micros(
            batch_id, micros, held_warming_rate=held_warming_rate
        )
        blocked = [v.to_dict() for v in verdicts if v.status == "BLOCK"]
        return HTTPStatus.OK, {
            "batch_id": batch_id,
            "in_window_count": partition.in_window_count,
            "dropped_out_of_window": partition.dropped_out_of_window,
            "padded_slot_count": partition.padded_slot_count,
            "receipts": [r.to_dict() for r in receipts],
            "decisions": [d.to_dict() for d in decisions],
            "verdicts": [v.to_dict() for v in verdicts],
            "held_pending_review": len(blocked),
            "blocked_verdicts": blocked,
        }

    def _handle_corroborate(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("batch_id is required")
        raw_readings = payload.get("late_readings")
        if not isinstance(raw_readings, list) or not raw_readings:
            raise ValueError("late_readings must be a non-empty list")
        late_readings = self.sampler.parse_readings(raw_readings)
        reason = str(payload.get("reason", "http_late_corroboration"))
        report = self.sentinel.corroborate_pending_batch(batch_id, late_readings, reason=reason)
        audit = self.probe.audit_reconcile(report.pile_id)
        return HTTPStatus.OK, {"report": report.to_dict(), "reconcile": audit.to_dict()}

    def _handle_rollback(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        target = str(payload.get("target_version", "")).strip()
        if not target:
            raise ValueError("target_version is required")
        reason = str(payload.get("reason", "api_rollback"))
        report = self.sentinel.rollback_version_and_isolate(target_version=target, reason=reason)
        return HTTPStatus.OK, report.to_dict()

    def _handle_audit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        mode = str(payload.get("mode", "reconcile")).strip().lower()
        if mode == "replay":
            report = self.probe.run_five_mode_replay()
            return HTTPStatus.OK, report.to_dict()
        pile_id = str(payload.get("pile_id", "")).strip()
        if not pile_id:
            cps = self.store.list_checkpoints()
            summaries = [self.probe.audit_reconcile(cp.pile_id).to_dict() for cp in cps]
            return HTTPStatus.OK, {"mode": "reconcile", "audits": summaries}
        summary = self.probe.audit_reconcile(pile_id)
        return HTTPStatus.OK, {"mode": "reconcile", "audit": summary.to_dict()}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18603,
    app: DarkTeaApp | None = None,
) -> tuple[ThreadingHTTPServer, DarkTeaApp]:
    """Create a ThreadingHTTPServer bound to host:port using stdlib http.server."""
    application = app or DarkTeaApp(db_path=":memory:")

    class DarkTeaRequestHandler(BaseHTTPRequestHandler):
        def _write_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, payload = application.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b""
            status, payload = application.dispatch("POST", self.path, body)
            self._write_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), DarkTeaRequestHandler)
    return server, application
