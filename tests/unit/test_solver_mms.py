"""Unit tests for DarcyHeat2D solver, discrete residual operator, and MMS convergence."""

from __future__ import annotations

import numpy as np

from surroguard.core.types import PhysicsInput
from surroguard.physics.darcy_heat_2d import (
    DarcyHeat2DProblem,
    DarcySparseSolver,
    run_mms_verification,
)


def test_mms_second_order_convergence() -> None:
    res = run_mms_verification((32, 64, 128))
    assert res["passed"] is True
    for order in res["orders"]:
        assert 1.85 <= order <= 2.15
    for rec in res["records"]:
        assert rec["discrete_residual"] < 1e-10
        assert rec["bc_residual"] < 1e-12


def test_exact_solver_residual_vs_perturbed_field() -> None:
    n = 32
    coords = np.linspace(0.0, 1.0, n)
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    K = 1.0 + 0.8 * (X > 0.5).astype(np.float64)
    f = 4.0 * np.sin(np.pi * X) * np.sin(np.pi * Y)
    bc = 0.2 * X

    inp = PhysicsInput(K=K, f=f, bc_values=bc, sample_id="unit_test", regime="test")
    problem = DarcyHeat2DProblem(grid_size=n)
    solver = DarcySparseSolver()

    sol = solver.solve(inp)
    assert sol.converged is True
    rep_exact = problem.compute_residual(inp, sol.field)
    assert rep_exact.pde_residual < 1e-10
    assert rep_exact.preconditioned_residual < 1e-10
    assert rep_exact.bc_residual < 1e-12

    rng = np.random.default_rng(42)
    noisy = sol.field + 0.05 * rng.normal(size=sol.field.shape)
    rep_noisy = problem.compute_residual(inp, noisy)
    assert rep_noisy.pde_residual > 1e-2
    assert rep_noisy.preconditioned_residual > 1e-3
    assert rep_noisy.bc_residual > 1e-2
