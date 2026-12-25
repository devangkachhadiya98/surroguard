"""Pydantic v2 request and response schemas for the SurroGuard REST API."""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ParametricSpec(BaseModel):
    regime: Literal["id", "near_ood", "far_ood", "custom"] = "id"
    contrast_ratio: float | None = Field(default=None, gt=1.0, le=1000.0)
    inclusion_type: Literal["none", "auto", "circle", "channel", "barrier", "mixed"] = "none"
    inclusion_strength: float | None = Field(default=None, gt=1.0, le=500.0)
    forcing_freq: float | None = Field(default=None, gt=0.1, le=20.0)
    bc_gradient: float | None = Field(default=None, ge=0.0, le=20.0)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)


class RawFieldsSpec(BaseModel):
    K: list[list[float]]
    f: list[list[float]]
    bc_values: list[list[float]]
    regime: str = "custom"

    @model_validator(mode="after")
    def validate_matrices(self) -> RawFieldsSpec:
        n = len(self.K)
        if n < 8:
            raise ValueError("Grid size must be at least 8x8.")
        for name, mat in (("K", self.K), ("f", self.f), ("bc_values", self.bc_values)):
            if len(mat) != n or any(len(row) != n for row in mat):
                raise ValueError(f"Field '{name}' must be a square {n}x{n} matrix.")
            for row in mat:
                for val in row:
                    if not math.isfinite(val):
                        raise ValueError(f"Field '{name}' contains non-finite value (NaN/Inf).")
        for row in self.K:
            for val in row:
                if val <= 0.0:
                    raise ValueError("Conductivity K must be strictly positive (> 0).")
        return self


class PredictRequest(BaseModel):
    parametric: ParametricSpec | None = None
    fields: RawFieldsSpec | None = None
    tolerance_eps: float = Field(default=0.05, gt=0.0, le=10.0)
    alpha: float = Field(default=0.05, gt=0.001, lt=0.5)
    policy: Literal["surroguard", "surrogate_only", "solver_only", "residual_only", "uq_only"] = (
        "surroguard"
    )
    include_fields: bool = False

    @model_validator(mode="after")
    def validate_exactly_one_input(self) -> PredictRequest:
        has_param = self.parametric is not None
        has_fields = self.fields is not None
        if has_param == has_fields:
            raise ValueError("Provide exactly one of 'parametric' or 'fields'.")
        return self


class BatchPredictRequest(BaseModel):
    items: list[PredictRequest] = Field(..., min_length=1, max_length=32)


class LatencyBreakdown(BaseModel):
    surrogate_ms: float
    residual_ms: float
    gate_ms: float
    solver_ms: float
    total_ms: float


class FieldSummary(BaseModel):
    min: float
    mean: float
    max: float
    l2_norm: float


class FieldPayload(BaseModel):
    K: list[list[float]]
    served_field: list[list[float]]
    residual_map: list[list[float]] | None = None
    surrogate_field: list[list[float]] | None = None
    std_field: list[list[float]] | None = None


class PredictResponse(BaseModel):
    request_id: str
    route_taken: Literal["FAST_PATH", "FALLBACK_PATH"]
    policy: str
    regime: str
    pde_residual: float | None
    bc_residual: float | None
    uq_mean: float | None
    uq_max: float | None
    conformal_bound: float
    risk_proxy_sigma: float
    quantile: float
    tolerance_eps: float
    alpha: float
    reason: str
    model_version: str
    latency: LatencyBreakdown
    field_summary: FieldSummary
    request_url: str
    fields: FieldPayload | None = None


class BatchPredictResponse(BaseModel):
    count: int
    fast_path_count: int
    fallback_count: int
    fallback_rate: float
    total_wall_ms: float
    items: list[PredictResponse]


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    ready: bool
    model_version: str | None = None
    detail: str | None = None


class OODQueueResponse(BaseModel):
    total: int
    items: list[dict[str, Any]]
