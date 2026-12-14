"""CLI to train the 3-member U-Net ensemble, export ONNX, and verify FP32 parity."""

from __future__ import annotations

import argparse
import json
import sys

from surroguard.core.config import load_config
from surroguard.models.export_onnx import export_and_benchmark
from surroguard.models.train import train_ensemble


def main() -> int:
    parser = argparse.ArgumentParser(description="Train SurroGuard U-Net ensemble and export ONNX.")
    parser.add_argument("--config", type=str, default=None, help="Path to TOML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_summary = train_ensemble(cfg)
    print("\n=== Training Complete ===")
    print(
        json.dumps(
            {
                "total_train_time_s": train_summary["total_train_time_s"],
                "ensemble_val_rel_l2_mean": train_summary["ensemble_val_rel_l2_mean"],
                "ensemble_val_rel_l2_median": train_summary["ensemble_val_rel_l2_median"],
            },
            indent=2,
        )
    )

    onnx_report = export_and_benchmark(cfg)
    print("\n=== ONNX Export Parity & CPU Latency ===")
    print(json.dumps(onnx_report, indent=2))
    return 0 if onnx_report["parity"]["parity_passed_1e4"] else 1


if __name__ == "__main__":
    sys.exit(main())
