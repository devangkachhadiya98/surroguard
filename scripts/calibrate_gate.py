"""CLI to fit risk proxies on validation predictions and calibrate split conformal gate."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from surroguard.core.config import load_config, resolve_repo_root
from surroguard.data.dataset import DarcyDataset, hash_sample_ids
from surroguard.gate.conformal import SplitConformalGate
from surroguard.gate.risk_proxy import extract_risk_features
from surroguard.models.runners import OnnxRunner
from surroguard.physics.darcy_heat_2d import DarcyHeat2DProblem


def _evaluate_split_for_gate(
    ds: DarcyDataset, problem: DarcyHeat2DProblem, runner: OnnxRunner
) -> tuple[np.ndarray, np.ndarray]:
    inputs_list = [ds.get_physics_input(i) for i in range(len(ds))]
    surr_list = runner.predict_batch(inputs_list)
    feats = np.empty((len(ds), 4), dtype=np.float64)
    rel_errors = np.empty(len(ds), dtype=np.float64)

    for i, (inp, surr) in enumerate(zip(inputs_list, surr_list, strict=True)):
        rep = problem.compute_residual(inp, surr.mean_field)
        feats[i] = extract_risk_features(inp, surr, rep)
        u_true = ds.u_exact[i]
        rel_errors[i] = float(
            np.linalg.norm(surr.mean_field - u_true) / (np.linalg.norm(u_true) + 1e-8)
        )
    return feats, rel_errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit risk proxy and calibrate split conformal gate.")
    parser.add_argument("--config", type=str, default=None, help="Path to TOML config.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = resolve_repo_root()
    data_dir = root / cfg.dataset.data_dir
    model_dir = root / cfg.model.model_dir
    reports_dir = root / cfg.benchmark.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_ds = DarcyDataset(data_dir / "train.npz", split_name="train")
    val_ds = DarcyDataset(data_dir / "val.npz", split_name="val")
    cal_ds = DarcyDataset(data_dir / "cal.npz", split_name="cal")

    # Anti-leakage check
    assert set(train_ds.sample_ids).isdisjoint(val_ds.sample_ids)
    assert set(train_ds.sample_ids).isdisjoint(cal_ds.sample_ids)
    assert set(val_ds.sample_ids).isdisjoint(cal_ds.sample_ids)

    problem = DarcyHeat2DProblem(grid_size=cfg.experiment.grid_size)
    runner = OnnxRunner(
        onnx_path=model_dir / "surroguard_ensemble.onnx",
        problem=problem,
        model_version=cfg.model.model_version,
    )

    val_feats, val_errs = _evaluate_split_for_gate(val_ds, problem, runner)
    cal_feats, cal_errs = _evaluate_split_for_gate(cal_ds, problem, runner)

    gate = SplitConformalGate.fit_and_calibrate(
        val_features=val_feats,
        val_errors=val_errs,
        cal_features=cal_feats,
        cal_errors=cal_errs,
        ridge_alpha=cfg.gate.ridge_alpha,
        eps_0=cfg.gate.eps_0,
        default_alpha=cfg.gate.alpha,
        metadata={
            "model_version": cfg.model.model_version,
            "train_ids_sha256": hash_sample_ids(train_ds.sample_ids),
            "val_ids_sha256": hash_sample_ids(val_ds.sample_ids),
            "cal_ids_sha256": hash_sample_ids(cal_ds.sample_ids),
            "val_rel_l2_mean": float(np.mean(val_errs)),
            "cal_rel_l2_mean": float(np.mean(cal_errs)),
        },
    )
    gate_path = gate.save(model_dir / "gate_calibration.json")
    summary = {
        "gate_calibration_path": str(gate_path.relative_to(root)).replace("\\", "/"),
        "default_alpha": cfg.gate.alpha,
        "metadata": gate.metadata,
        "surroguard_proxy_coef": gate.proxies["surroguard"].coef_.tolist(),
    }
    (reports_dir / "calibration_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
