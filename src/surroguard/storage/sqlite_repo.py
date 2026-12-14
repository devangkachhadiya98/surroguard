"""SQLite persistence repository for request audit logs, OOD capture queue, and model registry."""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from surroguard.core.types import OODStatus


def encode_array(arr: np.ndarray | None) -> dict[str, Any] | None:
    if arr is None:
        return None
    a32 = np.asarray(arr, dtype=np.float32)
    compressed = zlib.compress(a32.tobytes(), level=6)
    return {
        "shape": list(a32.shape),
        "dtype": "float32",
        "data_b64": base64.b64encode(compressed).decode("ascii"),
    }


def decode_array(blob: dict[str, Any] | None) -> np.ndarray | None:
    if blob is None:
        return None
    raw = zlib.decompress(base64.b64decode(blob["data_b64"]))
    return np.frombuffer(raw, dtype=np.float32).reshape(tuple(blob["shape"])).astype(np.float64)


class SQLiteRepository:
    """Thread-safe SQLite implementation of InspectionRepository."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS requests (
                request_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                policy TEXT NOT NULL,
                regime TEXT NOT NULL,
                route_taken TEXT NOT NULL,
                tolerance_eps REAL NOT NULL,
                alpha REAL NOT NULL,
                pde_residual REAL,
                bc_residual REAL,
                uq_mean REAL,
                uq_max REAL,
                conformal_bound REAL NOT NULL,
                risk_sigma REAL NOT NULL,
                surrogate_ms REAL NOT NULL,
                residual_ms REAL NOT NULL,
                gate_ms REAL NOT NULL,
                solver_ms REAL NOT NULL,
                total_ms REAL NOT NULL,
                model_version TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ood_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                request_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                status TEXT NOT NULL,
                regime TEXT NOT NULL,
                tolerance_eps REAL NOT NULL,
                pde_residual REAL NOT NULL,
                uq_mean REAL NOT NULL,
                conformal_bound REAL NOT NULL,
                solver_ms REAL NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS models (
                model_version TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                is_active INTEGER NOT NULL,
                runtime_name TEXT NOT NULL,
                onnx_path TEXT NOT NULL,
                onnx_sha256 TEXT NOT NULL,
                calibration_alpha REAL NOT NULL,
                calibration_quantile REAL NOT NULL,
                n_cal INTEGER NOT NULL,
                split_hashes_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def save_request(self, record: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        payload = {
            "K": encode_array(record.get("K")),
            "f": encode_array(record.get("f")),
            "bc_values": encode_array(record.get("bc_values")),
            "served_field": encode_array(record.get("served_field")),
            "residual_map": encode_array(record.get("residual_map")),
            "surrogate_field": encode_array(record.get("surrogate_field")),
        }
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO requests (
                    request_id, created_at, policy, regime, route_taken,
                    tolerance_eps, alpha, pde_residual, bc_residual,
                    uq_mean, uq_max, conformal_bound, risk_sigma,
                    surrogate_ms, residual_ms, gate_ms, solver_ms, total_ms,
                    model_version, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["request_id"],
                    now,
                    record["policy"],
                    record["regime"],
                    record["route_taken"],
                    float(record["tolerance_eps"]),
                    float(record["alpha"]),
                    record.get("pde_residual"),
                    record.get("bc_residual"),
                    record.get("uq_mean"),
                    record.get("uq_max"),
                    float(record["conformal_bound"]),
                    float(record["risk_sigma"]),
                    float(record["surrogate_ms"]),
                    float(record["residual_ms"]),
                    float(record["gate_ms"]),
                    float(record["solver_ms"]),
                    float(record["total_ms"]),
                    record["model_version"],
                    json.dumps(payload),
                ),
            )
            self._conn.commit()

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM requests WHERE request_id = ?", (request_id,)
            ).fetchone()
        if row is None:
            return None
        item = dict(row)
        payload = json.loads(item.pop("payload_json"))
        item["payload"] = {
            key: (decode_array(val).tolist() if val is not None else None)
            for key, val in payload.items()
        }
        return item

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT request_id, created_at, policy, regime, route_taken,
                       tolerance_eps, alpha, pde_residual, bc_residual,
                       uq_mean, uq_max, conformal_bound, risk_sigma,
                       surrogate_ms, residual_ms, gate_ms, solver_ms, total_ms,
                       model_version
                FROM requests
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def enqueue_ood(self, record: dict[str, Any]) -> int:
        now = datetime.now(timezone.utc).isoformat()
        status = record.get("status", OODStatus.PENDING.value)
        if isinstance(status, OODStatus):
            status = status.value
        payload = {
            "K": encode_array(record.get("K")),
            "f": encode_array(record.get("f")),
            "bc_values": encode_array(record.get("bc_values")),
            "exact_field": encode_array(record.get("exact_field")),
        }
        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO ood_queue (
                    request_id, created_at, status, regime, tolerance_eps,
                    pde_residual, uq_mean, conformal_bound, solver_ms, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["request_id"],
                    now,
                    status,
                    record["regime"],
                    float(record["tolerance_eps"]),
                    float(record["pde_residual"]),
                    float(record["uq_mean"]),
                    float(record["conformal_bound"]),
                    float(record["solver_ms"]),
                    json.dumps(payload),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def list_ood_queue(
        self, status: OODStatus | str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]:
        status_val = status.value if isinstance(status, OODStatus) else status
        with self._lock:
            if status_val:
                rows = self._conn.execute(
                    """
                    SELECT id, request_id, created_at, status, regime, tolerance_eps,
                           pde_residual, uq_mean, conformal_bound, solver_ms
                    FROM ood_queue
                    WHERE status = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (status_val, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT id, request_id, created_at, status, regime, tolerance_eps,
                           pde_residual, uq_mean, conformal_bound, solver_ms
                    FROM ood_queue
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
        return [dict(r) for r in rows]

    def count_ood_queue(self, status: OODStatus | str | None = None) -> int:
        status_val = status.value if isinstance(status, OODStatus) else status
        with self._lock:
            if status_val:
                row = self._conn.execute(
                    "SELECT COUNT(*) FROM ood_queue WHERE status = ?", (status_val,)
                ).fetchone()
            else:
                row = self._conn.execute("SELECT COUNT(*) FROM ood_queue").fetchone()
        return int(row[0])

    def register_model(self, model_record: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO models (
                    model_version, created_at, is_active, runtime_name, onnx_path,
                    onnx_sha256, calibration_alpha, calibration_quantile, n_cal,
                    split_hashes_json, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    model_record["model_version"],
                    now,
                    1 if model_record.get("is_active", True) else 0,
                    model_record["runtime_name"],
                    model_record["onnx_path"],
                    model_record["onnx_sha256"],
                    float(model_record["calibration_alpha"]),
                    float(model_record["calibration_quantile"]),
                    int(model_record["n_cal"]),
                    json.dumps(model_record.get("split_hashes", {})),
                    json.dumps(model_record.get("metadata", {})),
                ),
            )
            self._conn.commit()

    def list_models(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM models ORDER BY created_at DESC"
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            item = dict(r)
            item["is_active"] = bool(item["is_active"])
            item["split_hashes"] = json.loads(item.pop("split_hashes_json"))
            item["metadata"] = json.loads(item.pop("metadata_json"))
            out.append(item)
        return out
