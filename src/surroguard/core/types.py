"""Shared domain types for SurroGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class RouteDecision(str, Enum):
    FAST_PATH = "FAST_PATH"
    FALLBACK_PATH = "FALLBACK_PATH"


class OODStatus(str, Enum):
    PENDING = "PENDING"
    CONSUMED = "CONSUMED"
    ARCHIVED = "ARCHIVED"


@dataclass
class PhysicsInput:
    """Input fields defining a 2D steady-state Darcy/Heat boundary-value problem."""

    K: np.ndarray
    f: np.ndarray
    bc_values: np.ndarray
    sample_id: str = ""
    regime: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64)
        self.f = np.asarray(self.f, dtype=np.float64)
        self.bc_values = np.asarray(self.bc_values, dtype=np.float64)

        if self.K.ndim != 2 or self.K.shape[0] != self.K.shape[1]:
            raise ValueError(f"K must be a 2D square array, got shape {self.K.shape}.")
        if self.f.shape != self.K.shape or self.bc_values.shape != self.K.shape:
            raise ValueError(
                f"Shape mismatch: K={self.K.shape}, f={self.f.shape}, bc={self.bc_values.shape}."
            )
        if not (
            np.all(np.isfinite(self.K))
            and np.all(np.isfinite(self.f))
            and np.all(np.isfinite(self.bc_values))
        ):
            raise ValueError("PhysicsInput arrays must contain only finite values.")
        if np.any(self.K <= 0.0):
            raise ValueError("Conductivity K must be strictly positive everywhere.")

    @property
    def grid_size(self) -> int:
        return int(self.K.shape[0])

    @property
    def contrast_ratio(self) -> float:
        return float(np.max(self.K) / np.min(self.K))


@dataclass
class ResidualReport:
    """Zero-label physics residual evaluation on a predicted solution field."""

    pde_residual: float
    bc_residual: float
    residual_map: np.ndarray
    eval_time_ms: float
    preconditioned_residual: float = 0.0


@dataclass
class SolverResult:
    """Exact numerical solver output."""

    field: np.ndarray
    solve_time_ms: float
    converged: bool
    residual_norm: float
    solver_name: str = "DarcySparseSolver"


@dataclass
class SurrogateResult:
    """Neural surrogate prediction with epistemic/aleatoric uncertainty estimate."""

    mean_field: np.ndarray
    std_field: np.ndarray
    uq_mean: float
    uq_max: float
    inference_time_ms: float
    model_version: str
    runtime_name: str


@dataclass
class GateDecision:
    """Verification gate decision determining surrogate acceptance vs solver fallback."""

    route: RouteDecision
    conformal_bound: float
    risk_proxy_sigma: float
    quantile: float
    alpha: float
    tolerance_eps: float
    policy: str
    reason: str


@dataclass
class RoutedPrediction:
    """Complete end-to-end routed inference output."""

    request_id: str
    served_field: np.ndarray
    route_taken: RouteDecision
    surrogate_result: SurrogateResult | None
    residual_report: ResidualReport | None
    gate_decision: GateDecision
    solver_result: SolverResult | None
    surrogate_ms: float
    residual_ms: float
    gate_ms: float
    solver_ms: float
    total_ms: float
