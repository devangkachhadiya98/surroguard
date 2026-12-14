"""Protocol interfaces forming the SurroGuard scaling spine.

Phase 2/3 plugins (FNO, FEniCSx, Triton, Celery/Redis, Postgres) implement these
protocols without modifying routing or API serving logic.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np

from surroguard.core.types import (
    GateDecision,
    OODStatus,
    PhysicsInput,
    ResidualReport,
    SolverResult,
    SurrogateResult,
)


@runtime_checkable
class PhysicsProblem(Protocol):
    """Defines PDE input features, grid metadata, and zero-label discrete residual."""

    @property
    def name(self) -> str: ...

    @property
    def grid_size(self) -> int: ...

    def build_features(self, inputs: PhysicsInput) -> np.ndarray: ...

    def compute_residual(
        self, inputs: PhysicsInput, predicted_field: np.ndarray
    ) -> ResidualReport: ...


@runtime_checkable
class ReferenceSolver(Protocol):
    """Exact numerical reference solver invoked on fallback."""

    def solve(self, inputs: PhysicsInput) -> SolverResult: ...


@runtime_checkable
class SurrogateRunner(Protocol):
    """Inference runner for neural PDE surrogate models."""

    @property
    def model_version(self) -> str: ...

    @property
    def runtime_name(self) -> str: ...

    def predict(self, inputs: PhysicsInput) -> SurrogateResult: ...

    def predict_batch(self, inputs_list: list[PhysicsInput]) -> list[SurrogateResult]: ...


@runtime_checkable
class VerificationGate(Protocol):
    """Zero-label verification gate. Never accepts ground-truth solution fields."""

    def evaluate(
        self,
        inputs: PhysicsInput,
        surrogate_result: SurrogateResult,
        residual_report: ResidualReport,
        tolerance_eps: float,
        alpha: float = 0.05,
        policy: str = "surroguard",
    ) -> GateDecision: ...


@runtime_checkable
class FallbackDispatcher(Protocol):
    """Dispatches numerical fallback jobs (in-process thread pool or remote worker queue)."""

    def dispatch(self, inputs: PhysicsInput, solver: ReferenceSolver) -> SolverResult: ...

    def shutdown(self) -> None: ...


@runtime_checkable
class InspectionRepository(Protocol):
    """CRUD storage for request audit records, OOD capture queue, and model registry."""

    def save_request(self, record: dict[str, Any]) -> None: ...

    def get_request(self, request_id: str) -> dict[str, Any] | None: ...

    def list_requests(self, limit: int = 50) -> list[dict[str, Any]]: ...

    def enqueue_ood(self, record: dict[str, Any]) -> int: ...

    def list_ood_queue(
        self, status: OODStatus | str | None = None, limit: int = 100
    ) -> list[dict[str, Any]]: ...

    def count_ood_queue(self, status: OODStatus | str | None = None) -> int: ...

    def register_model(self, model_record: dict[str, Any]) -> None: ...

    def list_models(self) -> list[dict[str, Any]]: ...
