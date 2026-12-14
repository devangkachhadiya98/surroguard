"""CLI to verify DarcyHeat2D solver spatial convergence via Method of Manufactured Solutions."""

from __future__ import annotations

import json
import sys

from surroguard.physics.darcy_heat_2d import run_mms_verification


def main() -> int:
    result = run_mms_verification((32, 64, 128))
    print("=== DarcyHeat2D MMS Verification ===")
    print(
        f"{'Grid':>6} | {'h':>10} | {'L2 Err':>12} | {'Rel L2':>12} | "
        f"{'Order':>7} | {'Res':>10} | {'ms':>8}"
    )
    print("-" * 78)
    for rec in result["records"]:
        order_str = f"{rec['convergence_order']:.4f}" if "convergence_order" in rec else "   -   "
        print(
            f"{rec['grid_size']:>6d} | {rec['h']:>10.6f} | {rec['l2_error']:>12.4e} | "
            f"{rec['rel_l2_error']:>12.4e} | {order_str:>7} | {rec['discrete_residual']:>10.2e} | "
            f"{rec['solve_time_ms']:>8.2f}"
        )
    print("\nSummary JSON:")
    print(json.dumps({"orders": result["orders"], "passed": result["passed"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
