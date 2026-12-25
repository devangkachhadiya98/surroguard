"""2D anisotropic/heterogeneous steady-state Darcy/Heat PDE problem and exact sparse solver."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from surroguard.core.types import PhysicsInput, ResidualReport, SolverResult
from surroguard.physics.registry import register_problem


def make_grid(grid_size: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Create (X, Y) coordinates on [0, 1]^2 with indexing='xy' and spacing h."""
    coords = np.linspace(0.0, 1.0, grid_size, dtype=np.float64)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    h = 1.0 / float(grid_size - 1)
    return X, Y, h


def make_boundary_mask(grid_size: int) -> np.ndarray:
    """Return boolean boundary mask of shape (N, N) for Dirichlet nodes."""
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True
    return mask


def assemble_system(
    K: np.ndarray, f: np.ndarray, bc_values: np.ndarray
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Assemble 5-point finite-volume/difference sparse linear system A u = b in float64.

    Interface conductivities use harmonic averaging to preserve flux continuity
    across discontinuous conductivity inclusions.
    """
    K = np.asarray(K, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    bc_values = np.asarray(bc_values, dtype=np.float64)

    n = K.shape[0]
    h = 1.0 / float(n - 1)
    inv_h2 = 1.0 / (h * h)
    num_nodes = n * n

    # Interior grid indices (1..n-2, 1..n-2)
    ii, jj = np.meshgrid(
        np.arange(1, n - 1, dtype=np.int64),
        np.arange(1, n - 1, dtype=np.int64),
        indexing="ij",
    )
    p_int = (ii * n + jj).ravel()

    K_c = K[1:-1, 1:-1]
    K_e = (2.0 * K_c * K[1:-1, 2:] / (K_c + K[1:-1, 2:])).ravel()
    K_w = (2.0 * K_c * K[1:-1, :-2] / (K_c + K[1:-1, :-2])).ravel()
    K_n = (2.0 * K_c * K[2:, 1:-1] / (K_c + K[2:, 1:-1])).ravel()
    K_s = (2.0 * K_c * K[:-2, 1:-1] / (K_c + K[:-2, 1:-1])).ravel()

    diag_int = (K_e + K_w + K_n + K_s) * inv_h2

    # Boundary nodes
    bc_mask = make_boundary_mask(n)
    p_bc = np.flatnonzero(bc_mask.ravel())
    diag_bc = np.ones_like(p_bc, dtype=np.float64)

    rows = np.concatenate([p_int, p_int, p_int, p_int, p_int, p_bc])
    cols = np.concatenate([p_int, p_int + 1, p_int - 1, p_int + n, p_int - n, p_bc])
    vals = np.concatenate(
        [
            diag_int,
            -K_e * inv_h2,
            -K_w * inv_h2,
            -K_n * inv_h2,
            -K_s * inv_h2,
            diag_bc,
        ]
    )

    A = sparse.coo_matrix((vals, (rows, cols)), shape=(num_nodes, num_nodes)).tocsr()

    b = np.zeros(num_nodes, dtype=np.float64)
    b[p_int] = f[1:-1, 1:-1].ravel()
    b[p_bc] = bc_values.ravel()[p_bc]
    return A, b


class DarcyHeat2DProblem:
    """PhysicsProblem implementation for 2D steady-state heterogeneous diffusion."""

    def __init__(self, grid_size: int = 64) -> None:
        self._grid_size = int(grid_size)
        self._X, self._Y, _ = make_grid(self._grid_size)
        self._bc_mask_float = make_boundary_mask(self._grid_size).astype(np.float32)
        self._bc_mask_bool = make_boundary_mask(self._grid_size)

    @property
    def name(self) -> str:
        return "darcy_heat_2d"

    @property
    def grid_size(self) -> int:
        return self._grid_size

    def build_features(self, inputs: PhysicsInput) -> np.ndarray:
        """Construct 6-channel float32 tensor [log_K, f, bc_mask, bc_values, X, Y]."""
        if inputs.grid_size != self._grid_size:
            raise ValueError(f"Expected grid_size={self._grid_size}, got {inputs.grid_size}.")
        log_k = np.log(inputs.K).astype(np.float32)
        f = inputs.f.astype(np.float32)
        bc_mask = self._bc_mask_float
        bc_vals = (inputs.bc_values * self._bc_mask_bool).astype(np.float32)
        x_coord = self._X.astype(np.float32)
        y_coord = self._Y.astype(np.float32)
        return np.stack([log_k, f, bc_mask, bc_vals, x_coord, y_coord], axis=0)

    def compute_residual(self, inputs: PhysicsInput, predicted_field: np.ndarray) -> ResidualReport:
        """Compute zero-label discrete PDE and boundary residuals in float64."""
        t0 = time.perf_counter()
        pred = np.asarray(predicted_field, dtype=np.float64)
        n = inputs.grid_size
        if pred.shape != (n, n):
            raise ValueError(f"Expected predicted_field shape ({n}, {n}), got {pred.shape}.")

        A, b = assemble_system(inputs.K, inputs.f, inputs.bc_values)
        raw = A @ pred.ravel() - b
        b_norm = float(np.linalg.norm(b))
        r_pde = float(np.linalg.norm(raw) / (b_norm + 1e-8))

        diag = np.maximum(np.abs(A.diagonal()), 1e-12)
        r_jac = float(np.linalg.norm(raw / diag) / (np.linalg.norm(pred) + 1e-8))

        bc_mask = make_boundary_mask(n)
        r_bc = float(np.max(np.abs(pred[bc_mask] - inputs.bc_values[bc_mask])))
        residual_map = np.abs(raw).reshape(n, n)
        eval_ms = (time.perf_counter() - t0) * 1000.0
        return ResidualReport(
            pde_residual=r_pde,
            bc_residual=r_bc,
            residual_map=residual_map,
            eval_time_ms=eval_ms,
            preconditioned_residual=r_jac,
        )


class DarcySparseSolver:
    """Exact SciPy sparse direct solver for DarcyHeat2D."""

    def solve(self, inputs: PhysicsInput) -> SolverResult:
        t0 = time.perf_counter()
        A, b = assemble_system(inputs.K, inputs.f, inputs.bc_values)
        u_flat = spsolve(A, b)
        solve_ms = (time.perf_counter() - t0) * 1000.0

        u = np.asarray(u_flat, dtype=np.float64).reshape(inputs.grid_size, inputs.grid_size)
        raw = A @ u.ravel() - b
        res_norm = float(np.linalg.norm(raw) / (np.linalg.norm(b) + 1e-8))
        converged = bool(np.all(np.isfinite(u)) and res_norm < 1e-10)
        return SolverResult(
            field=u,
            solve_time_ms=solve_ms,
            converged=converged,
            residual_norm=res_norm,
            solver_name="DarcySparseSolver(spsolve)",
        )


def run_mms_verification(
    grid_sizes: tuple[int, ...] = (32, 64, 128),
) -> dict[str, Any]:
    """Verify spatial convergence order (~2.0) via Method of Manufactured Solutions."""
    solver = DarcySparseSolver()
    problem_cache: dict[int, DarcyHeat2DProblem] = {}
    records: list[dict[str, float | int]] = []

    for n in grid_sizes:
        X, Y, h = make_grid(n)
        pi = math.pi
        u_star = np.sin(pi * X) * np.sin(pi * Y)
        ux = pi * np.cos(pi * X) * np.sin(pi * Y)
        uy = pi * np.sin(pi * X) * np.cos(pi * Y)

        K = 1.0 + 0.5 * np.sin(pi * X) * np.cos(pi * Y) + 0.25 * X * Y
        Kx = 0.5 * pi * np.cos(pi * X) * np.cos(pi * Y) + 0.25 * Y
        Ky = -0.5 * pi * np.sin(pi * X) * np.sin(pi * Y) + 0.25 * X

        # -div(K grad u*) = 2 * pi^2 * K * u* - Kx * ux - Ky * uy
        f = 2.0 * (pi**2) * K * u_star - Kx * ux - Ky * uy
        bc_values = np.zeros_like(u_star)

        inp = PhysicsInput(K=K, f=f, bc_values=bc_values, sample_id=f"mms_{n}", regime="mms")
        res = solver.solve(inp)
        problem = problem_cache.setdefault(n, DarcyHeat2DProblem(grid_size=n))
        rep = problem.compute_residual(inp, res.field)

        diff = res.field - u_star
        l2_err = float(h * np.linalg.norm(diff))
        rel_l2_err = float(np.linalg.norm(diff) / (np.linalg.norm(u_star) + 1e-12))
        max_err = float(np.max(np.abs(diff)))

        records.append(
            {
                "grid_size": int(n),
                "h": h,
                "l2_error": l2_err,
                "rel_l2_error": rel_l2_err,
                "max_error": max_err,
                "discrete_residual": rep.pde_residual,
                "bc_residual": rep.bc_residual,
                "solve_time_ms": res.solve_time_ms,
            }
        )

    orders: list[float] = []
    for idx in range(1, len(records)):
        r_prev = records[idx - 1]
        r_curr = records[idx]
        order = math.log(float(r_prev["l2_error"]) / float(r_curr["l2_error"])) / math.log(
            float(r_prev["h"]) / float(r_curr["h"])
        )
        orders.append(order)
        r_curr["convergence_order"] = order

    passed = all(1.85 <= o <= 2.15 for o in orders) and all(
        float(r["discrete_residual"]) < 1e-10 for r in records
    )
    return {"records": records, "orders": orders, "passed": passed}


register_problem("darcy_heat_2d", DarcyHeat2DProblem, DarcySparseSolver)
