"""Plugin registry for PDE physics problems and reference solvers."""

from __future__ import annotations

from collections.abc import Callable

from surroguard.core.protocols import PhysicsProblem, ReferenceSolver

_PROBLEM_REGISTRY: dict[
    str, tuple[Callable[..., PhysicsProblem], Callable[..., ReferenceSolver]]
] = {}


def register_problem(
    name: str,
    problem_factory: Callable[..., PhysicsProblem],
    solver_factory: Callable[..., ReferenceSolver],
) -> None:
    """Register a PhysicsProblem and matching ReferenceSolver under a unique slug."""
    _PROBLEM_REGISTRY[name] = (problem_factory, solver_factory)


def get_problem(name: str, **kwargs) -> tuple[PhysicsProblem, ReferenceSolver]:
    """Instantiate a registered (PhysicsProblem, ReferenceSolver) pair."""
    if name not in _PROBLEM_REGISTRY:
        available = ", ".join(sorted(_PROBLEM_REGISTRY))
        raise KeyError(f"Unknown physics problem '{name}'. Registered: [{available}]")
    prob_cls, solver_cls = _PROBLEM_REGISTRY[name]
    return prob_cls(**kwargs), solver_cls()


def list_problems() -> list[str]:
    """List all registered physics problem slugs."""
    return sorted(_PROBLEM_REGISTRY)
