"""Hybrid routing engine and in-process fallback dispatcher."""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from surroguard.core.protocols import (
    FallbackDispatcher,
    InspectionRepository,
    PhysicsProblem,
    ReferenceSolver,
    SurrogateRunner,
    VerificationGate,
)
from surroguard.core.types import (
    GateDecision,
    OODStatus,
    PhysicsInput,
    RouteDecision,
    RoutedPrediction,
    SolverResult,
)


class InProcessDispatcher:
    """Bounded thread-pool fallback dispatcher for v0.1 single-node serving."""

    def __init__(self, max_workers: int = 4) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="solver")

    def dispatch(self, inputs: PhysicsInput, solver: ReferenceSolver) -> SolverResult:
        future = self._executor.submit(solver.solve, inputs)
        return future.result()

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)


class HybridRouter:
    """Routes physics inference requests between neural surrogate and exact solver."""

    def __init__(
        self,
        problem: PhysicsProblem,
        solver: ReferenceSolver,
        surrogate: SurrogateRunner,
        gate: VerificationGate,
        dispatcher: FallbackDispatcher | None = None,
        repository: InspectionRepository | None = None,
    ) -> None:
        self.problem = problem
        self.solver = solver
        self.surrogate = surrogate
        self.gate = gate
        self.dispatcher = dispatcher or InProcessDispatcher(max_workers=4)
        self.repository = repository

    def route(
        self,
        inputs: PhysicsInput,
        tolerance_eps: float = 0.05,
        alpha: float = 0.05,
        policy: str = "surroguard",
        persist: bool = True,
    ) -> RoutedPrediction:
        """Execute gated inference, falling back to ReferenceSolver if risk exceeds tolerance."""
        t_total_start = time.perf_counter()
        request_id = str(uuid.uuid4())

        if policy == "solver_only":
            solver_res = self.dispatcher.dispatch(inputs, self.solver)
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            gate_dec = GateDecision(
                route=RouteDecision.FALLBACK_PATH,
                conformal_bound=0.0,
                risk_proxy_sigma=0.0,
                quantile=0.0,
                alpha=alpha,
                tolerance_eps=tolerance_eps,
                policy=policy,
                reason="Policy solver_only forces exact solver",
            )
            routed = RoutedPrediction(
                request_id=request_id,
                served_field=solver_res.field,
                route_taken=RouteDecision.FALLBACK_PATH,
                surrogate_result=None,
                residual_report=None,
                gate_decision=gate_dec,
                solver_result=solver_res,
                surrogate_ms=0.0,
                residual_ms=0.0,
                gate_ms=0.0,
                solver_ms=solver_res.solve_time_ms,
                total_ms=total_ms,
            )
            if persist and self.repository is not None:
                self._persist_record(inputs, routed)
            return routed

        surr_res = self.surrogate.predict(inputs)
        res_rep = self.problem.compute_residual(inputs, surr_res.mean_field)

        t_gate_start = time.perf_counter()
        if policy == "surrogate_only":
            gate_dec = GateDecision(
                route=RouteDecision.FAST_PATH,
                conformal_bound=0.0,
                risk_proxy_sigma=0.0,
                quantile=0.0,
                alpha=alpha,
                tolerance_eps=tolerance_eps,
                policy=policy,
                reason="Policy surrogate_only accepts surrogate unconditionally",
            )
        else:
            gate_dec = self.gate.evaluate(
                inputs=inputs,
                surrogate_result=surr_res,
                residual_report=res_rep,
                tolerance_eps=tolerance_eps,
                alpha=alpha,
                policy=policy,
            )
        gate_ms = (time.perf_counter() - t_gate_start) * 1000.0

        solver_res: SolverResult | None = None
        solver_ms = 0.0
        if gate_dec.route == RouteDecision.FALLBACK_PATH:
            solver_res = self.dispatcher.dispatch(inputs, self.solver)
            solver_ms = solver_res.solve_time_ms
            served_field = solver_res.field
        else:
            served_field = surr_res.mean_field

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        routed = RoutedPrediction(
            request_id=request_id,
            served_field=served_field,
            route_taken=gate_dec.route,
            surrogate_result=surr_res,
            residual_report=res_rep,
            gate_decision=gate_dec,
            solver_result=solver_res,
            surrogate_ms=surr_res.inference_time_ms,
            residual_ms=res_rep.eval_time_ms,
            gate_ms=gate_ms,
            solver_ms=solver_ms,
            total_ms=total_ms,
        )
        if persist and self.repository is not None:
            self._persist_record(inputs, routed)
        return routed

    def _persist_record(self, inputs: PhysicsInput, routed: RoutedPrediction) -> None:
        assert self.repository is not None
        surr = routed.surrogate_result
        rep = routed.residual_report
        gate = routed.gate_decision

        record = {
            "request_id": routed.request_id,
            "policy": gate.policy,
            "regime": inputs.regime,
            "route_taken": routed.route_taken.value,
            "tolerance_eps": gate.tolerance_eps,
            "alpha": gate.alpha,
            "pde_residual": rep.pde_residual if rep else None,
            "bc_residual": rep.bc_residual if rep else None,
            "uq_mean": surr.uq_mean if surr else None,
            "uq_max": surr.uq_max if surr else None,
            "conformal_bound": gate.conformal_bound,
            "risk_sigma": gate.risk_proxy_sigma,
            "surrogate_ms": routed.surrogate_ms,
            "residual_ms": routed.residual_ms,
            "gate_ms": routed.gate_ms,
            "solver_ms": routed.solver_ms,
            "total_ms": routed.total_ms,
            "model_version": surr.model_version if surr else "solver_only",
            "K": inputs.K,
            "f": inputs.f,
            "bc_values": inputs.bc_values,
            "served_field": routed.served_field,
            "residual_map": rep.residual_map if rep else None,
            "surrogate_field": surr.mean_field if surr else None,
        }
        self.repository.save_request(record)

        if (
            routed.route_taken == RouteDecision.FALLBACK_PATH
            and routed.solver_result is not None
            and gate.policy != "solver_only"
        ):
            self.repository.enqueue_ood(
                {
                    "request_id": routed.request_id,
                    "status": OODStatus.PENDING.value,
                    "regime": inputs.regime,
                    "tolerance_eps": gate.tolerance_eps,
                    "pde_residual": rep.pde_residual if rep else 0.0,
                    "uq_mean": surr.uq_mean if surr else 0.0,
                    "conformal_bound": gate.conformal_bound,
                    "solver_ms": routed.solver_ms,
                    "K": inputs.K,
                    "f": inputs.f,
                    "bc_values": inputs.bc_values,
                    "exact_field": routed.solver_result.field,
                }
            )
