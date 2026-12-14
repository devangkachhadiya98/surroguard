"""Unit tests for HybridRouter routing, spy solver non-invocation on FAST_PATH, and OOD capture."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from surroguard.core.types import (
    OODStatus,
    PhysicsInput,
    RouteDecision,
    SolverResult,
    SurrogateResult,
)
from surroguard.gate.conformal import SplitConformalGate
from surroguard.gate.router import HybridRouter
from surroguard.physics.darcy_heat_2d import DarcyHeat2DProblem, DarcySparseSolver
from surroguard.storage.sqlite_repo import SQLiteRepository


class _DummySurrogate:
    """Deterministic surrogate returning either accurate or perturbed field."""

    def __init__(self, exact_field: np.ndarray, perturb: float = 0.0, uq: float = 1e-4) -> None:
        self._field = exact_field + perturb
        self._uq = uq

    @property
    def model_version(self) -> str:
        return "dummy-v0"

    @property
    def runtime_name(self) -> str:
        return "Dummy"

    def predict(self, inputs: PhysicsInput) -> SurrogateResult:
        std_f = np.full_like(self._field, self._uq)
        return SurrogateResult(
            mean_field=self._field,
            std_field=std_f,
            uq_mean=self._uq,
            uq_max=self._uq,
            inference_time_ms=0.2,
            model_version=self.model_version,
            runtime_name=self.runtime_name,
        )

    def predict_batch(self, inputs_list: list[PhysicsInput]) -> list[SurrogateResult]:
        return [self.predict(inp) for inp in inputs_list]


class _SpySolver:
    def __init__(self) -> None:
        self.calls = 0
        self._real = DarcySparseSolver()

    def solve(self, inputs: PhysicsInput) -> SolverResult:
        self.calls += 1
        return self._real.solve(inputs)


def _make_sample_and_gate() -> tuple[PhysicsInput, np.ndarray, SplitConformalGate]:
    n = 16
    coords = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    K = np.ones((n, n)) + 0.5 * np.sin(np.pi * X)
    f = 2.0 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    bc = np.zeros((n, n))
    inp = PhysicsInput(K=K, f=f, bc_values=bc, sample_id="s0", regime="id")
    exact = DarcySparseSolver().solve(inp).field

    rng = np.random.default_rng(1)
    val_x = rng.normal(loc=-4.0, scale=0.5, size=(60, 4))
    val_err = np.full(60, 0.02)
    cal_x = rng.normal(loc=-4.0, scale=0.5, size=(60, 4))
    cal_err = np.full(60, 0.02)
    gate = SplitConformalGate.fit_and_calibrate(
        val_features=val_x,
        val_errors=val_err,
        cal_features=cal_x,
        cal_errors=cal_err,
        default_alpha=0.05,
    )
    return inp, exact, gate


def test_fast_path_never_invokes_solver_and_fallback_inserts_ood(tmp_path: Path) -> None:
    inp, exact, gate = _make_sample_and_gate()
    problem = DarcyHeat2DProblem(grid_size=16)
    repo = SQLiteRepository(tmp_path / "test.db")

    # High tolerance -> FAST_PATH, solver spy must have 0 calls
    spy_fast = _SpySolver()
    router_fast = HybridRouter(
        problem=problem,
        solver=spy_fast,
        surrogate=_DummySurrogate(exact, perturb=0.0, uq=1e-5),
        gate=gate,
        repository=repo,
    )
    out_fast = router_fast.route(inp, tolerance_eps=0.50, alpha=0.05)
    assert out_fast.route_taken == RouteDecision.FAST_PATH
    assert spy_fast.calls == 0
    assert repo.count_ood_queue(OODStatus.PENDING) == 0

    # Low tolerance -> FALLBACK_PATH, solver spy invoked once, exact field returned, 1 PENDING OOD row
    spy_slow = _SpySolver()
    router_slow = HybridRouter(
        problem=problem,
        solver=spy_slow,
        surrogate=_DummySurrogate(exact, perturb=0.25, uq=0.1),
        gate=gate,
        repository=repo,
    )
    out_slow = router_slow.route(inp, tolerance_eps=0.001, alpha=0.05)
    assert out_slow.route_taken == RouteDecision.FALLBACK_PATH
    assert spy_slow.calls == 1
    np.testing.assert_allclose(out_slow.served_field, exact, atol=1e-12)
    assert repo.count_ood_queue(OODStatus.PENDING) == 1
