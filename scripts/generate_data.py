"""CLI to verify solver convergence and generate deterministic ID/Near-OOD/Far-OOD splits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from surroguard.core.config import load_config, resolve_repo_root
from surroguard.data.dataset import assert_disjoint_splits
from surroguard.data.generator import generate_all_splits
from surroguard.physics.darcy_heat_2d import run_mms_verification


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SurroGuard DarcyHeat2D datasets.")
    parser.add_argument("--config", type=str, default=None, help="Path to TOML config.")
    args = parser.parse_args()

    mms = run_mms_verification((32, 64, 128))
    if not mms["passed"]:
        print(
            "ERROR: MMS solver verification failed; aborting dataset generation.",
            file=sys.stderr,
        )
        return 1
    print(f"MMS verification passed (orders={[round(o, 4) for o in mms['orders']]}).")

    cfg = load_config(args.config)
    manifest = generate_all_splits(cfg)

    data_dir = Path(cfg.dataset.data_dir)
    if not data_dir.is_absolute():
        data_dir = resolve_repo_root() / data_dir
    assert_disjoint_splits(data_dir)
    print("Split disjointness verified (0 overlapping sample IDs or fields).")
    print(json.dumps(manifest["splits"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
