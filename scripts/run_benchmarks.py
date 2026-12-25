"""CLI to run the full 6-policy ablation benchmark and generate CSV/JSON/PNG outputs."""

from __future__ import annotations

import argparse
import json
import sys

from surroguard.core.config import load_config, resolve_repo_root
from surroguard.evaluation.ablation import run_ablation_benchmark
from surroguard.evaluation.plots import generate_all_plots


def main() -> int:
    parser = argparse.ArgumentParser(description="Run SurroGuard 6-policy ablation benchmark.")
    parser.add_argument("--config", type=str, default=None, help="Path to TOML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    payload = run_ablation_benchmark(cfg)
    reports_dir = resolve_repo_root() / cfg.benchmark.reports_dir
    plots = generate_all_plots(payload, reports_dir=reports_dir)

    print("=== Ablation Benchmark Complete (tol=0.05) ===")
    tol05 = [r for r in payload["policy_results"] if abs(r["tolerance_eps"] - 0.05) < 1e-9]
    print(
        f"{'Regime':<10} | {'Policy':<16} | {'SLA Vio%':>8} | {'Cov%':>7} | "
        f"{'FB%':>7} | {'Speedup':>8} | {'p50 ms':>8}"
    )
    print("-" * 80)
    for r in tol05:
        cov = (
            f"{r['empirical_coverage'] * 100:.1f}%"
            if r["empirical_coverage"] is not None
            else "  -   "
        )
        print(
            f"{r['regime']:<10} | {r['policy']:<16} | {r['sla_violation_rate'] * 100:>7.2f}% | "
            f"{cov:>7} | {r['fallback_rate'] * 100:>6.1f}% | "
            f"{r['effective_speedup']:>7.2f}x | {r['p50_ms']:>8.3f}"
        )
    print("\nE2E Sequential Cross-Check:")
    print(json.dumps(payload["e2e_router_crosscheck"], indent=2))
    print(f"\nGenerated {len(plots)} figures in {reports_dir / 'figures'}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
