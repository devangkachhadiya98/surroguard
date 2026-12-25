"""FastAPI route definitions for SurroGuard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from surroguard.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    FieldPayload,
    FieldSummary,
    HealthResponse,
    LatencyBreakdown,
    OODQueueResponse,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
)
from surroguard.core.types import OODStatus, PhysicsInput, RouteDecision
from surroguard.data.generator import sample_parametric_input

router = APIRouter()


def _build_physics_input(req: PredictRequest, expected_grid: int) -> PhysicsInput:
    if req.parametric is not None:
        p = req.parametric
        rng = np.random.default_rng(p.seed)
        return sample_parametric_input(
            regime=p.regime,
            grid_size=expected_grid,
            rng=rng,
            sample_id=f"api_{p.regime}_{p.seed}",
            contrast_ratio=p.contrast_ratio,
            inclusion_type=p.inclusion_type,
            inclusion_strength=p.inclusion_strength,
            forcing_freq=p.forcing_freq,
            bc_gradient=p.bc_gradient,
        )
    assert req.fields is not None
    if len(req.fields.K) != expected_grid:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {expected_grid}x{expected_grid} grid, got {len(req.fields.K)}.",
        )
    return PhysicsInput(
        K=np.asarray(req.fields.K, dtype=np.float64),
        f=np.asarray(req.fields.f, dtype=np.float64),
        bc_values=np.asarray(req.fields.bc_values, dtype=np.float64),
        sample_id="api_raw",
        regime=req.fields.regime,
    )


def _format_prediction(inp: PhysicsInput, routed: Any, include_fields: bool) -> PredictResponse:
    sf = routed.served_field
    summary = FieldSummary(
        min=float(np.min(sf)),
        mean=float(np.mean(sf)),
        max=float(np.max(sf)),
        l2_norm=float(np.linalg.norm(sf)),
    )
    fields_payload = None
    if include_fields:
        fields_payload = FieldPayload(
            K=inp.K.tolist(),
            served_field=sf.tolist(),
            residual_map=(
                routed.residual_report.residual_map.tolist()
                if routed.residual_report is not None
                else None
            ),
            surrogate_field=(
                routed.surrogate_result.mean_field.tolist()
                if routed.surrogate_result is not None
                else None
            ),
            std_field=(
                routed.surrogate_result.std_field.tolist()
                if routed.surrogate_result is not None
                else None
            ),
        )

    return PredictResponse(
        request_id=routed.request_id,
        route_taken=routed.route_taken.value,
        policy=routed.gate_decision.policy,
        regime=inp.regime,
        pde_residual=routed.residual_report.pde_residual if routed.residual_report else None,
        bc_residual=routed.residual_report.bc_residual if routed.residual_report else None,
        uq_mean=routed.surrogate_result.uq_mean if routed.surrogate_result else None,
        uq_max=routed.surrogate_result.uq_max if routed.surrogate_result else None,
        conformal_bound=routed.gate_decision.conformal_bound,
        risk_proxy_sigma=routed.gate_decision.risk_proxy_sigma,
        quantile=routed.gate_decision.quantile,
        tolerance_eps=routed.gate_decision.tolerance_eps,
        alpha=routed.gate_decision.alpha,
        reason=routed.gate_decision.reason,
        model_version=(
            routed.surrogate_result.model_version if routed.surrogate_result else "solver_only"
        ),
        latency=LatencyBreakdown(
            surrogate_ms=round(routed.surrogate_ms, 3),
            residual_ms=round(routed.residual_ms, 3),
            gate_ms=round(routed.gate_ms, 3),
            solver_ms=round(routed.solver_ms, 3),
            total_ms=round(routed.total_ms, 3),
        ),
        field_summary=summary,
        request_url=f"/api/v1/requests/{routed.request_id}",
        fields=fields_payload,
    )


def _record_metrics(request: Request, inp: PhysicsInput, routed: Any) -> None:
    metrics = request.app.state.metrics
    policy = routed.gate_decision.policy
    route_str = routed.route_taken.value
    metrics["requests_total"].labels(policy=policy, route=route_str).inc()
    metrics["latency_seconds"].labels(route=route_str).observe(routed.total_ms / 1000.0)
    if routed.route_taken == RouteDecision.FALLBACK_PATH and policy != "solver_only":
        metrics["fallback_total"].labels(policy=policy, regime=inp.regime).inc()
    if routed.residual_report is not None:
        metrics["last_residual"].set(routed.residual_report.pde_residual)
    metrics["last_bound"].set(routed.gate_decision.conformal_bound)
    metrics["ood_queue_depth"].set(request.app.state.repo.count_ood_queue(OODStatus.PENDING))


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@router.get("/ready", response_model=ReadyResponse)
def ready(request: Request, response: Response) -> ReadyResponse:
    if not getattr(request.app.state, "ready", False):
        response.status_code = 503
        return ReadyResponse(
            ready=False,
            model_version=None,
            detail=getattr(request.app.state, "readiness_error", "Artifacts not loaded"),
        )
    return ReadyResponse(
        ready=True,
        model_version=request.app.state.model_version,
        detail="ONNX session and conformal gate ready",
    )


@router.get("/metrics")
def metrics(request: Request) -> Response:
    payload = generate_latest(request.app.state.prom_registry)
    return Response(content=payload, media_type=CONTENT_TYPE_LATEST)


@router.post("/api/v1/predict", response_model=PredictResponse)
def predict(req: PredictRequest, request: Request) -> PredictResponse:
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(
            status_code=503,
            detail=getattr(request.app.state, "readiness_error", "Service not ready."),
        )
    grid_size = request.app.state.grid_size
    inp = _build_physics_input(req, expected_grid=grid_size)
    routed = request.app.state.router.route(
        inp,
        tolerance_eps=req.tolerance_eps,
        alpha=req.alpha,
        policy=req.policy,
        persist=True,
    )
    _record_metrics(request, inp, routed)
    return _format_prediction(inp, routed, include_fields=req.include_fields)


@router.post("/api/v1/predict/batch", response_model=BatchPredictResponse)
def predict_batch(req: BatchPredictRequest, request: Request) -> BatchPredictResponse:
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(
            status_code=503,
            detail=getattr(request.app.state, "readiness_error", "Service not ready."),
        )
    max_batch = request.app.state.max_batch_size
    if len(req.items) > max_batch:
        raise HTTPException(status_code=422, detail=f"Max batch size is {max_batch}.")

    t0 = time.perf_counter()
    grid_size = request.app.state.grid_size
    responses: list[PredictResponse] = []
    fallback_count = 0
    for item in req.items:
        inp = _build_physics_input(item, expected_grid=grid_size)
        routed = request.app.state.router.route(
            inp,
            tolerance_eps=item.tolerance_eps,
            alpha=item.alpha,
            policy=item.policy,
            persist=True,
        )
        _record_metrics(request, inp, routed)
        if routed.route_taken == RouteDecision.FALLBACK_PATH:
            fallback_count += 1
        responses.append(_format_prediction(inp, routed, include_fields=item.include_fields))

    total_wall_ms = (time.perf_counter() - t0) * 1000.0
    n = len(responses)
    return BatchPredictResponse(
        count=n,
        fast_path_count=n - fallback_count,
        fallback_count=fallback_count,
        fallback_rate=round(fallback_count / max(1, n), 4),
        total_wall_ms=round(total_wall_ms, 3),
        items=responses,
    )


@router.get("/api/v1/requests")
def list_requests(request: Request, limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
    return {"items": request.app.state.repo.list_requests(limit=limit)}


@router.get("/api/v1/requests/{request_id}")
def get_request_detail(request_id: str, request: Request) -> dict[str, Any]:
    row = request.app.state.repo.get_request(request_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Request '{request_id}' not found.")
    return row


@router.get("/api/v1/jobs/{request_id}")
def get_job_detail(request_id: str, request: Request) -> dict[str, Any]:
    """Alias for /api/v1/requests/{request_id}."""
    return get_request_detail(request_id, request)


@router.get("/api/v1/ood-queue", response_model=OODQueueResponse)
def get_ood_queue(
    request: Request,
    status: OODStatus | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> OODQueueResponse:
    items = request.app.state.repo.list_ood_queue(status=status, limit=limit)
    total = request.app.state.repo.count_ood_queue(status=status)
    return OODQueueResponse(total=total, items=items)


@router.get("/api/v1/benchmarks")
def get_benchmarks(request: Request) -> dict[str, Any]:
    reports_dir = Path(request.app.state.reports_dir)
    for fname in ("benchmarks_v02.json", "benchmarks_v01.json"):
        bench_file = reports_dir / fname
        if bench_file.is_file():
            return json.loads(bench_file.read_text(encoding="utf-8"))
    raise HTTPException(
        status_code=404,
        detail="Benchmark report not generated yet. Run scripts/run_benchmarks.py.",
    )


@router.get("/api/v1/models")
def get_models(request: Request) -> dict[str, Any]:
    return {"items": request.app.state.repo.list_models()}
