"""FastAPI application factory with artifact verification and Prometheus registry."""

from __future__ import annotations

import hashlib
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from surroguard.api.routes import router
from surroguard.core.config import load_config, resolve_repo_root
from surroguard.core.types import OODStatus
from surroguard.gate.conformal import SplitConformalGate
from surroguard.gate.router import HybridRouter, InProcessDispatcher
from surroguard.models.runners import OnnxRunner
from surroguard.physics.darcy_heat_2d import DarcyHeat2DProblem, DarcySparseSolver
from surroguard.storage.sqlite_repo import SQLiteRepository


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def create_app(
    config_path: str | Path | None = None,
    onnx_path: str | Path | None = None,
    calibration_path: str | Path | None = None,
    db_path: str | Path | None = None,
    reports_dir: str | Path | None = None,
    grid_size_override: int | None = None,
) -> FastAPI:
    """Create a configured SurroGuard FastAPI application instance."""
    root = resolve_repo_root()
    cfg = load_config(config_path or os.environ.get("SURROGUARD_CONFIG"))
    grid_size = int(grid_size_override or cfg.experiment.grid_size)

    resolved_onnx = Path(
        onnx_path
        or os.environ.get("SURROGUARD_ONNX_PATH")
        or (root / cfg.model.model_dir / "surroguard_ensemble.onnx")
    )
    resolved_cal = Path(
        calibration_path
        or os.environ.get("SURROGUARD_CALIBRATION_PATH")
        or (root / cfg.model.model_dir / "gate_calibration.json")
    )
    resolved_db = Path(
        db_path or os.environ.get("SURROGUARD_DB_PATH") or (root / cfg.service.db_path)
    )
    resolved_reports = Path(
        reports_dir
        or os.environ.get("SURROGUARD_REPORTS_DIR")
        or (root / cfg.benchmark.reports_dir)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        prom_registry = CollectorRegistry()
        app.state.prom_registry = prom_registry
        app.state.metrics = {
            "requests_total": Counter(
                "surroguard_requests_total",
                "Total inference requests served",
                labelnames=["policy", "route"],
                registry=prom_registry,
            ),
            "fallback_total": Counter(
                "surroguard_fallback_total",
                "Total fallback events triggered by verification gate",
                labelnames=["policy", "regime"],
                registry=prom_registry,
            ),
            "latency_seconds": Histogram(
                "surroguard_request_latency_seconds",
                "End-to-end request latency in seconds",
                labelnames=["route"],
                registry=prom_registry,
            ),
            "last_residual": Gauge(
                "surroguard_last_pde_residual",
                "Most recent surrogate PDE residual",
                registry=prom_registry,
            ),
            "last_bound": Gauge(
                "surroguard_last_conformal_bound",
                "Most recent calibrated conformal error bound",
                registry=prom_registry,
            ),
            "ood_queue_depth": Gauge(
                "surroguard_ood_queue_depth",
                "Number of PENDING items in OOD capture queue",
                registry=prom_registry,
            ),
        }

        repo = SQLiteRepository(resolved_db)
        dispatcher = InProcessDispatcher(max_workers=cfg.service.fallback_workers)
        app.state.repo = repo
        app.state.dispatcher = dispatcher
        app.state.grid_size = grid_size
        app.state.max_batch_size = cfg.service.max_batch_size
        app.state.reports_dir = resolved_reports
        app.state.metrics["ood_queue_depth"].set(repo.count_ood_queue(OODStatus.PENDING))

        try:
            problem = DarcyHeat2DProblem(grid_size=grid_size)
            solver = DarcySparseSolver()
            runner = OnnxRunner(
                onnx_path=resolved_onnx,
                problem=problem,
                model_version=cfg.model.model_version,
            )
            gate = SplitConformalGate.load(resolved_cal)
            app.state.router = HybridRouter(
                problem=problem,
                solver=solver,
                surrogate=runner,
                gate=gate,
                dispatcher=dispatcher,
                repository=repo,
            )
            app.state.model_version = runner.model_version
            app.state.ready = True
            app.state.readiness_error = None

            repo.register_model(
                {
                    "model_version": runner.model_version,
                    "is_active": True,
                    "runtime_name": runner.runtime_name,
                    "onnx_path": str(resolved_onnx),
                    "onnx_sha256": _sha256(resolved_onnx),
                    "calibration_alpha": gate.default_alpha,
                    "calibration_quantile": gate.get_quantile("surroguard", gate.default_alpha),
                    "n_cal": int(
                        gate.metadata.get("n_cal", len(gate.scores.get("surroguard", [])))
                    ),
                    "split_hashes": {
                        "train": gate.metadata.get("train_ids_sha256", ""),
                        "val": gate.metadata.get("val_ids_sha256", ""),
                        "cal": gate.metadata.get("cal_ids_sha256", ""),
                    },
                    "metadata": gate.metadata,
                }
            )
        except Exception as exc:
            app.state.router = None
            app.state.model_version = None
            app.state.ready = False
            app.state.readiness_error = f"{type(exc).__name__}: {exc}"

        try:
            yield
        finally:
            dispatcher.shutdown()
            repo.close()

    app = FastAPI(
        title="SurroGuard API",
        version="0.2.0",
        description="Risk-Gated Neural Surrogate Serving with Automatic Numerical Solver Fallback",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
