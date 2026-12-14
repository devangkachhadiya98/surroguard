"""ONNX Runtime export, FP32 numerical parity check, and CPU latency benchmark."""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from surroguard.core.config import SurroGuardConfig, resolve_repo_root
from surroguard.data.dataset import DarcyDataset
from surroguard.models.unet import EnsembleUNet, UNet2D
from surroguard.physics.darcy_heat_2d import DarcySparseSolver


def load_pytorch_ensemble(ckpt_path: str | Path) -> EnsembleUNet:
    """Reconstruct EnsembleUNet on CPU from saved checkpoint."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    base_ch = int(ckpt["base_channels"])
    ens_size = int(ckpt["ensemble_size"])
    members = [UNet2D(in_channels=6, base_channels=base_ch) for _ in range(ens_size)]
    model = EnsembleUNet(members)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def export_ensemble_to_onnx(
    ensemble: EnsembleUNet,
    onnx_path: str | Path,
    grid_size: int = 64,
) -> Path:
    """Export EnsembleUNet to ONNX opset 17 with dynamic batch dimension."""
    out = Path(onnx_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ensemble_cpu = ensemble.cpu().eval()
    dummy = torch.randn(1, 6, grid_size, grid_size, dtype=torch.float32)

    torch.onnx.export(
        ensemble_cpu,
        dummy,
        str(out),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["inputs"],
        output_names=["mean_field", "std_field"],
        dynamic_axes={
            "inputs": {0: "batch"},
            "mean_field": {0: "batch"},
            "std_field": {0: "batch"},
        },
        dynamo=False,
    )
    model_proto = onnx.load(str(out))
    onnx.checker.check_model(model_proto)
    return out


def verify_onnx_parity_and_latency(
    ensemble: EnsembleUNet,
    onnx_path: str | Path,
    val_ds: DarcyDataset | None = None,
    grid_size: int = 64,
    warmup_runs: int = 10,
    bench_runs: int = 50,
    intra_threads: int = 4,
) -> dict[str, Any]:
    """Verify FP32 PyTorch vs ONNX Runtime parity and measure honest CPU latency."""
    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3
    sess_opts.intra_op_num_threads = intra_threads
    session = ort.InferenceSession(
        str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )

    if val_ds is not None:
        n_check = min(32, len(val_ds))
        sample_batch = val_ds.features[:n_check].astype(np.float32)
        physics_inputs = [val_ds.get_physics_input(i) for i in range(min(bench_runs, len(val_ds)))]
    else:
        rng = np.random.default_rng(7)
        sample_batch = rng.normal(size=(8, 6, grid_size, grid_size)).astype(np.float32)
        physics_inputs = []

    with torch.no_grad():
        pt_mean, pt_std = ensemble(torch.from_numpy(sample_batch))
        pt_mean_np = pt_mean.numpy()
        pt_std_np = pt_std.numpy()

    ort_mean_np, ort_std_np = session.run(None, {"inputs": sample_batch})

    mean_max_diff = float(np.max(np.abs(pt_mean_np - ort_mean_np)))
    mean_avg_diff = float(np.mean(np.abs(pt_mean_np - ort_mean_np)))
    std_max_diff = float(np.max(np.abs(pt_std_np - ort_std_np)))
    std_avg_diff = float(np.mean(np.abs(pt_std_np - ort_std_np)))

    single_x = sample_batch[:1]
    single_torch = torch.from_numpy(single_x)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = ensemble(single_torch)
    for _ in range(warmup_runs):
        _ = session.run(None, {"inputs": single_x})

    # PyTorch CPU latency (single sample)
    pt_times: list[float] = []
    with torch.no_grad():
        for _ in range(bench_runs):
            t0 = time.perf_counter()
            _ = ensemble(single_torch)
            pt_times.append((time.perf_counter() - t0) * 1000.0)

    # ONNX Runtime CPU latency (single sample)
    ort_single_times: list[float] = []
    for _ in range(bench_runs):
        t0 = time.perf_counter()
        _ = session.run(None, {"inputs": single_x})
        ort_single_times.append((time.perf_counter() - t0) * 1000.0)

    # ONNX Runtime CPU latency (batch=16)
    batch16 = np.repeat(single_x, 16, axis=0)
    for _ in range(warmup_runs):
        _ = session.run(None, {"inputs": batch16})
    ort_b16_times: list[float] = []
    for _ in range(min(30, bench_runs)):
        t0 = time.perf_counter()
        _ = session.run(None, {"inputs": batch16})
        ort_b16_times.append((time.perf_counter() - t0) * 1000.0)

    # SciPy spsolve latency on real inputs if provided
    solver_times: list[float] = []
    if physics_inputs:
        solver = DarcySparseSolver()
        for inp in physics_inputs[: min(5, warmup_runs)]:
            _ = solver.solve(inp)
        for inp in physics_inputs:
            res = solver.solve(inp)
            solver_times.append(res.solve_time_ms)

    def _stats(arr: list[float]) -> dict[str, float]:
        if not arr:
            return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean_ms": round(float(np.mean(a)), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
        }

    b16_stats = _stats(ort_b16_times)
    b16_per_item = round(b16_stats["mean_ms"] / 16.0, 3)

    return {
        "parity": {
            "batch_checked": int(sample_batch.shape[0]),
            "mean_max_abs_diff": mean_max_diff,
            "mean_avg_abs_diff": mean_avg_diff,
            "std_max_abs_diff": std_max_diff,
            "std_avg_abs_diff": std_avg_diff,
            "parity_passed_1e4": bool(mean_max_diff < 1e-4 and std_max_diff < 1e-4),
        },
        "latency_cpu": {
            "environment": {
                "os": platform.platform(),
                "cpu_count": os.cpu_count(),
                "ort_intra_threads": intra_threads,
                "ort_version": ort.__version__,
                "warmup_runs": warmup_runs,
                "bench_runs": bench_runs,
            },
            "pytorch_cpu_b1": _stats(pt_times),
            "onnx_cpu_b1": _stats(ort_single_times),
            "onnx_cpu_b16_total": b16_stats,
            "onnx_cpu_b16_per_item_ms": b16_per_item,
            "scipy_spsolve_b1": _stats(solver_times),
        },
    }


def export_and_benchmark(cfg: SurroGuardConfig) -> dict[str, Any]:
    """Export trained ensemble checkpoint to ONNX and save parity + latency report."""
    root = resolve_repo_root()
    model_dir = Path(cfg.model.model_dir)
    if not model_dir.is_absolute():
        model_dir = root / model_dir
    data_dir = Path(cfg.dataset.data_dir)
    if not data_dir.is_absolute():
        data_dir = root / data_dir
    reports_dir = Path(cfg.benchmark.reports_dir)
    if not reports_dir.is_absolute():
        reports_dir = root / reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    ensemble = load_pytorch_ensemble(model_dir / "ensemble.pt")
    onnx_path = export_ensemble_to_onnx(
        ensemble, model_dir / "surroguard_ensemble.onnx", grid_size=cfg.experiment.grid_size
    )
    val_ds = DarcyDataset(data_dir / "val.npz", split_name="val")
    report = verify_onnx_parity_and_latency(
        ensemble,
        onnx_path,
        val_ds=val_ds,
        grid_size=cfg.experiment.grid_size,
        warmup_runs=cfg.benchmark.warmup_runs,
        bench_runs=50,
    )
    report["onnx_size_mb"] = round(onnx_path.stat().st_size / (1024.0**2), 3)
    (reports_dir / "onnx_parity_latency.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report
