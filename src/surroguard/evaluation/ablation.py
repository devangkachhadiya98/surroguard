"""6-policy ablation benchmark harness across ID, Near-OOD, and Far-OOD test splits."""

from __future__ import annotations

import csv
import json
import os
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from surroguard.core.config import SurroGuardConfig, resolve_repo_root
from surroguard.core.types import RouteDecision
from surroguard.data.dataset import DarcyDataset
from surroguard.data.generator import sample_parametric_input
from surroguard.evaluation.metrics import (
    empirical_coverage,
    relative_l2_error,
    sla_violation_rate,
    spearman_and_pearson,
    summarize_latencies,
)
from surroguard.gate.conformal import SplitConformalGate
from surroguard.gate.router import HybridRouter, InProcessDispatcher
from surroguard.models.export_onnx import export_ensemble_to_onnx, load_pytorch_ensemble
from surroguard.models.runners import OnnxRunner
from surroguard.physics.darcy_heat_2d import DarcyHeat2DProblem, DarcySparseSolver


def _benchmark_resolution_scaling(
    model_dir: Path,
    id_fallback_rate_tol05: float,
    grid_sizes: tuple[int, ...] = (64, 128, 256),
    intra_threads: int = 4,
) -> list[dict[str, Any]]:
    """Measure real solver vs ONNX CPU vs PyTorch GPU latency across grid resolutions."""
    ckpt_path = model_dir / "ensemble.pt"
    if not ckpt_path.is_file():
        return []

    ensemble_cpu = load_pytorch_ensemble(ckpt_path).eval()
    has_cuda = torch.cuda.is_available()
    ensemble_gpu = load_pytorch_ensemble(ckpt_path).cuda().eval() if has_cuda else None
    solver = DarcySparseSolver()
    rng = np.random.default_rng(2026)

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for n in grid_sizes:
            warmup = 3 if n <= 128 else 1
            runs = 10 if n <= 128 else 5

            problem = DarcyHeat2DProblem(grid_size=n)
            inp = sample_parametric_input("id", n, rng, sample_id=f"scale_{n}")
            feats = problem.build_features(inp)[None, ...].astype(np.float32)

            # Export resolution-specific ONNX graph from the exact trained weights
            onnx_n = export_ensemble_to_onnx(
                ensemble_cpu, Path(tmp_dir) / f"ens_{n}.onnx", grid_size=n
            )
            sess_opts = ort.SessionOptions()
            sess_opts.log_severity_level = 3
            sess_opts.intra_op_num_threads = intra_threads
            session = ort.InferenceSession(
                str(onnx_n), sess_options=sess_opts, providers=["CPUExecutionProvider"]
            )

            # Exact SciPy sparse solver timing
            for _ in range(warmup):
                _ = solver.solve(inp)
            sol_times: list[float] = []
            for _ in range(runs):
                sol_times.append(solver.solve(inp).solve_time_ms)
            sol_ms = float(np.mean(sol_times))

            # ONNX Runtime CPU timing
            for _ in range(warmup):
                _ = session.run(None, {"inputs": feats})
            onnx_times: list[float] = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = session.run(None, {"inputs": feats})
                onnx_times.append((time.perf_counter() - t0) * 1000.0)
            onnx_ms = float(np.mean(onnx_times))

            # PyTorch GPU timing (when CUDA available)
            gpu_ms: float | None = None
            gpu_speedup: float | None = None
            gated_gpu_speedup: float | None = None
            if ensemble_gpu is not None:
                xg = torch.from_numpy(feats).cuda()
                with torch.no_grad():
                    for _ in range(warmup):
                        _ = ensemble_gpu(xg)
                    torch.cuda.synchronize()
                    gpu_times: list[float] = []
                    for _ in range(runs):
                        t0 = time.perf_counter()
                        _ = ensemble_gpu(xg)
                        torch.cuda.synchronize()
                        gpu_times.append((time.perf_counter() - t0) * 1000.0)
                gpu_ms = round(float(np.mean(gpu_times)), 3)
                gpu_speedup = round(sol_ms / max(gpu_ms, 1e-6), 2)
                gated_gpu_ms = gpu_ms + id_fallback_rate_tol05 * sol_ms
                gated_gpu_speedup = round(sol_ms / max(gated_gpu_ms, 1e-6), 2)

            onnx_speedup = round(sol_ms / max(onnx_ms, 1e-6), 2)
            gated_cpu_ms = onnx_ms + id_fallback_rate_tol05 * sol_ms
            gated_cpu_speedup = round(sol_ms / max(gated_cpu_ms, 1e-6), 2)

            records.append(
                {
                    "grid_size": int(n),
                    "dofs": int(n * n),
                    "warmup_runs": warmup,
                    "bench_runs": runs,
                    "scipy_spsolve_ms": round(sol_ms, 3),
                    "onnx_cpu_b1_ms": round(onnx_ms, 3),
                    "onnx_cpu_speedup": onnx_speedup,
                    "projected_gated_cpu_speedup": gated_cpu_speedup,
                    "pytorch_gpu_b1_ms": gpu_ms,
                    "pytorch_gpu_speedup": gpu_speedup,
                    "projected_gated_gpu_speedup": gated_gpu_speedup,
                }
            )
    return records


def run_ablation_benchmark(cfg: SurroGuardConfig) -> dict[str, Any]:
    """Evaluate all 6 routing policies across ID, Near-OOD, and Far-OOD test splits."""
    root = resolve_repo_root()
    data_dir = root / cfg.dataset.data_dir
    model_dir = root / cfg.model.model_dir
    reports_dir = root / cfg.benchmark.reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    problem = DarcyHeat2DProblem(grid_size=cfg.experiment.grid_size)
    solver = DarcySparseSolver()
    runner = OnnxRunner(
        onnx_path=model_dir / "surroguard_ensemble.onnx",
        problem=problem,
        model_version=cfg.model.model_version,
        intra_op_threads=4,
    )
    gate = SplitConformalGate.load(model_dir / "gate_calibration.json")

    splits = [
        ("id", "test_id.npz"),
        ("near_ood", "test_near_ood.npz"),
        ("far_ood", "test_far_ood.npz"),
    ]

    # Warmup ONNX and SciPy solver
    warmup_ds = DarcyDataset(data_dir / "val.npz", split_name="val")
    n_warm = min(cfg.benchmark.warmup_runs, len(warmup_ds))
    for i in range(n_warm):
        inp_w = warmup_ds.get_physics_input(i)
        s_w = runner.predict(inp_w)
        _ = problem.compute_residual(inp_w, s_w.mean_field)
        _ = solver.solve(inp_w)

    policy_rows: list[dict[str, Any]] = []
    scatter_points: list[dict[str, Any]] = []
    correlation_by_regime: dict[str, dict[str, float]] = {}
    raw_correlation_by_regime: dict[str, dict[str, float]] = {}
    example_far_ood: dict[str, Any] | None = None

    all_jac_vals: list[float] = []
    all_res_vals: list[float] = []
    all_err_vals: list[float] = []

    for regime_name, filename in splits:
        ds = DarcyDataset(data_dir / filename, split_name=Path(filename).stem)
        n = len(ds)
        inputs_list = [ds.get_physics_input(i) for i in range(n)]

        surr_ms = np.empty(n, dtype=np.float64)
        res_ms = np.empty(n, dtype=np.float64)
        sol_ms = np.empty(n, dtype=np.float64)
        surr_err = np.empty(n, dtype=np.float64)
        sol_err = np.empty(n, dtype=np.float64)
        pde_res = np.empty(n, dtype=np.float64)
        jac_res = np.empty(n, dtype=np.float64)
        uq_mean = np.empty(n, dtype=np.float64)

        surr_results = []
        res_reports = []
        sol_results = []

        for i, inp in enumerate(inputs_list):
            t0 = time.perf_counter()
            s_res = runner.predict(inp)
            surr_ms[i] = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            r_rep = problem.compute_residual(inp, s_res.mean_field)
            res_ms[i] = (time.perf_counter() - t1) * 1000.0

            t2 = time.perf_counter()
            exact_sol = solver.solve(inp)
            sol_ms[i] = (time.perf_counter() - t2) * 1000.0

            u_true = ds.u_exact[i]
            surr_err[i] = relative_l2_error(s_res.mean_field, u_true)
            sol_err[i] = relative_l2_error(exact_sol.field, u_true)
            pde_res[i] = r_rep.pde_residual
            jac_res[i] = r_rep.preconditioned_residual
            uq_mean[i] = s_res.uq_mean

            surr_results.append(s_res)
            res_reports.append(r_rep)
            sol_results.append(exact_sol)

        all_jac_vals.extend(jac_res.tolist())
        all_res_vals.extend(pde_res.tolist())
        all_err_vals.extend(surr_err.tolist())
        correlation_by_regime[regime_name] = spearman_and_pearson(jac_res, surr_err)
        raw_correlation_by_regime[regime_name] = spearman_and_pearson(pde_res, surr_err)

        # Save example Far-OOD sample with highest error for diagnostic figure
        if regime_name == "far_ood":
            idx_max = int(np.argmax(surr_err))
            example_far_ood = {
                "sample_id": inputs_list[idx_max].sample_id,
                "contrast_ratio": float(inputs_list[idx_max].contrast_ratio),
                "surrogate_rel_l2": float(surr_err[idx_max]),
                "pde_residual": float(pde_res[idx_max]),
                "uq_mean": float(uq_mean[idx_max]),
                "K": inputs_list[idx_max].K.tolist(),
                "surrogate_field": surr_results[idx_max].mean_field.tolist(),
                "exact_field": sol_results[idx_max].field.tolist(),
                "residual_map": res_reports[idx_max].residual_map.tolist(),
            }

        solver_total_ms = float(np.sum(sol_ms))

        for tol in cfg.benchmark.tolerances:
            alpha = cfg.gate.alpha

            # Evaluate gated policies (surroguard, residual_only, uq_only)
            gated_outputs: dict[str, dict[str, np.ndarray]] = {}
            for gpol in ("surroguard", "residual_only", "uq_only"):
                bounds = np.empty(n, dtype=np.float64)
                fallbacks = np.zeros(n, dtype=bool)
                gate_times = np.empty(n, dtype=np.float64)

                for i in range(n):
                    tg = time.perf_counter()
                    dec = gate.evaluate(
                        inputs_list[i],
                        surr_results[i],
                        res_reports[i],
                        tolerance_eps=tol,
                        alpha=alpha,
                        policy=gpol,
                    )
                    gate_times[i] = (time.perf_counter() - tg) * 1000.0
                    bounds[i] = dec.conformal_bound
                    fallbacks[i] = dec.route == RouteDecision.FALLBACK_PATH

                served_err = np.where(fallbacks, sol_err, surr_err)
                total_lat = surr_ms + res_ms + gate_times + np.where(fallbacks, sol_ms, 0.0)
                lat_stats = summarize_latencies(total_lat)
                speedup = solver_total_ms / max(float(np.sum(total_lat)), 1e-6)

                gated_outputs[gpol] = {"fallbacks": fallbacks, "bounds": bounds}
                policy_rows.append(
                    {
                        "policy": gpol,
                        "regime": regime_name,
                        "n_samples": n,
                        "tolerance_eps": tol,
                        "alpha": alpha,
                        "surrogate_rel_l2_mean": round(float(np.mean(surr_err)), 5),
                        "served_rel_l2_mean": round(float(np.mean(served_err)), 5),
                        "served_rel_l2_p95": round(float(np.percentile(served_err, 95)), 5),
                        "sla_violation_rate": round(sla_violation_rate(served_err, tol), 4),
                        "sla_violation_std": 0.0,
                        "empirical_coverage": round(empirical_coverage(surr_err, bounds), 4),
                        "fallback_rate": round(float(np.mean(fallbacks)), 4),
                        "effective_speedup": round(speedup, 3),
                        "mean_ms": lat_stats["mean_ms"],
                        "p50_ms": lat_stats["p50_ms"],
                        "p95_ms": lat_stats["p95_ms"],
                        "total_ms": lat_stats["total_ms"],
                    }
                )

                if tol == cfg.gate.default_tolerance_eps and gpol == "surroguard":
                    for i in range(n):
                        scatter_points.append(
                            {
                                "regime": regime_name,
                                "preconditioned_residual": float(jac_res[i]),
                                "pde_residual": float(pde_res[i]),
                                "uq_mean": float(uq_mean[i]),
                                "contrast_ratio": float(inputs_list[i].contrast_ratio),
                                "conformal_bound": float(bounds[i]),
                                "true_rel_l2": float(surr_err[i]),
                                "fallback": bool(fallbacks[i]),
                            }
                        )

            # Policy 1: Surrogate-Only (0% fallback)
            surr_lat = summarize_latencies(surr_ms)
            policy_rows.append(
                {
                    "policy": "surrogate_only",
                    "regime": regime_name,
                    "n_samples": n,
                    "tolerance_eps": tol,
                    "alpha": alpha,
                    "surrogate_rel_l2_mean": round(float(np.mean(surr_err)), 5),
                    "served_rel_l2_mean": round(float(np.mean(surr_err)), 5),
                    "served_rel_l2_p95": round(float(np.percentile(surr_err, 95)), 5),
                    "sla_violation_rate": round(sla_violation_rate(surr_err, tol), 4),
                    "sla_violation_std": 0.0,
                    "empirical_coverage": None,
                    "fallback_rate": 0.0,
                    "effective_speedup": round(
                        solver_total_ms / max(float(np.sum(surr_ms)), 1e-6), 3
                    ),
                    "mean_ms": surr_lat["mean_ms"],
                    "p50_ms": surr_lat["p50_ms"],
                    "p95_ms": surr_lat["p95_ms"],
                    "total_ms": surr_lat["total_ms"],
                }
            )

            # Policy 2: Solver-Only (100% fallback)
            sol_lat = summarize_latencies(sol_ms)
            policy_rows.append(
                {
                    "policy": "solver_only",
                    "regime": regime_name,
                    "n_samples": n,
                    "tolerance_eps": tol,
                    "alpha": alpha,
                    "surrogate_rel_l2_mean": round(float(np.mean(surr_err)), 5),
                    "served_rel_l2_mean": round(float(np.mean(sol_err)), 5),
                    "served_rel_l2_p95": round(float(np.percentile(sol_err, 95)), 5),
                    "sla_violation_rate": round(sla_violation_rate(sol_err, tol), 4),
                    "sla_violation_std": 0.0,
                    "empirical_coverage": None,
                    "fallback_rate": 1.0,
                    "effective_speedup": 1.0,
                    "mean_ms": sol_lat["mean_ms"],
                    "p50_ms": sol_lat["p50_ms"],
                    "p95_ms": sol_lat["p95_ms"],
                    "total_ms": sol_lat["total_ms"],
                }
            )

            # Policy 3: Random-Fallback (matched to SurroGuard fallback count across 3 seeds)
            sg_fb = gated_outputs["surroguard"]["fallbacks"]
            k_fb = int(np.sum(sg_fb))
            rnd_vios: list[float] = []
            rnd_rel_means: list[float] = []
            rnd_rel_p95s: list[float] = []
            rnd_speedups: list[float] = []
            rnd_p50s: list[float] = []
            rnd_p95s: list[float] = []
            rnd_means: list[float] = []
            rnd_totals: list[float] = []

            for rseed in cfg.benchmark.random_seeds:
                rng = np.random.default_rng(rseed)
                fb_mask = np.zeros(n, dtype=bool)
                if k_fb > 0:
                    chosen = rng.choice(n, size=k_fb, replace=False)
                    fb_mask[chosen] = True
                served_err = np.where(fb_mask, sol_err, surr_err)
                total_lat = surr_ms + np.where(fb_mask, sol_ms, 0.0)
                ls = summarize_latencies(total_lat)
                rnd_vios.append(sla_violation_rate(served_err, tol))
                rnd_rel_means.append(float(np.mean(served_err)))
                rnd_rel_p95s.append(float(np.percentile(served_err, 95)))
                rnd_speedups.append(solver_total_ms / max(float(np.sum(total_lat)), 1e-6))
                rnd_means.append(ls["mean_ms"])
                rnd_p50s.append(ls["p50_ms"])
                rnd_p95s.append(ls["p95_ms"])
                rnd_totals.append(ls["total_ms"])

            policy_rows.append(
                {
                    "policy": "random_fallback",
                    "regime": regime_name,
                    "n_samples": n,
                    "tolerance_eps": tol,
                    "alpha": alpha,
                    "surrogate_rel_l2_mean": round(float(np.mean(surr_err)), 5),
                    "served_rel_l2_mean": round(float(np.mean(rnd_rel_means)), 5),
                    "served_rel_l2_p95": round(float(np.mean(rnd_rel_p95s)), 5),
                    "sla_violation_rate": round(float(np.mean(rnd_vios)), 4),
                    "sla_violation_std": round(float(np.std(rnd_vios)), 4),
                    "empirical_coverage": None,
                    "fallback_rate": round(k_fb / float(n), 4),
                    "effective_speedup": round(float(np.mean(rnd_speedups)), 3),
                    "mean_ms": round(float(np.mean(rnd_means)), 4),
                    "p50_ms": round(float(np.mean(rnd_p50s)), 4),
                    "p95_ms": round(float(np.mean(rnd_p95s)), 4),
                    "total_ms": round(float(np.mean(rnd_totals)), 3),
                }
            )

    # Direct uncached sequential end-to-end router wall-clock cross-check at tol=0.05
    dispatcher = InProcessDispatcher(max_workers=1)
    router = HybridRouter(
        problem=problem,
        solver=solver,
        surrogate=runner,
        gate=gate,
        dispatcher=dispatcher,
        repository=None,
    )
    e2e_check: dict[str, Any] = {}
    try:
        for reg_name, fname in (("id", "test_id.npz"), ("far_ood", "test_far_ood.npz")):
            ds = DarcyDataset(data_dir / fname, split_name=Path(fname).stem)
            inps = [ds.get_physics_input(i) for i in range(min(50, len(ds)))]
            t_sol = time.perf_counter()
            for inp in inps:
                _ = router.route(inp, policy="solver_only", persist=False)
            sol_wall_ms = (time.perf_counter() - t_sol) * 1000.0

            t_sg = time.perf_counter()
            fb_cnt = 0
            for inp in inps:
                out = router.route(
                    inp,
                    tolerance_eps=cfg.gate.default_tolerance_eps,
                    alpha=cfg.gate.alpha,
                    policy="surroguard",
                    persist=False,
                )
                if out.route_taken == RouteDecision.FALLBACK_PATH:
                    fb_cnt += 1
            sg_wall_ms = (time.perf_counter() - t_sg) * 1000.0
            e2e_check[reg_name] = {
                "n_samples": len(inps),
                "solver_only_wall_ms": round(sol_wall_ms, 2),
                "surroguard_wall_ms": round(sg_wall_ms, 2),
                "e2e_speedup": round(sol_wall_ms / max(sg_wall_ms, 1e-6), 3),
                "fallback_rate": round(fb_cnt / len(inps), 4),
            }
    finally:
        dispatcher.shutdown()

    overall_corr = spearman_and_pearson(np.asarray(all_jac_vals), np.asarray(all_err_vals))
    overall_raw_corr = spearman_and_pearson(np.asarray(all_res_vals), np.asarray(all_err_vals))

    id_tol05_row = [
        r
        for r in policy_rows
        if r["policy"] == "surroguard"
        and r["regime"] == "id"
        and abs(r["tolerance_eps"] - cfg.gate.default_tolerance_eps) < 1e-9
    ]
    id_fb_tol05 = float(id_tol05_row[0]["fallback_rate"]) if id_tol05_row else 0.0
    scaling_records = _benchmark_resolution_scaling(
        model_dir=model_dir,
        id_fallback_rate_tol05=id_fb_tol05,
        grid_sizes=(64, 128, 256),
        intra_threads=4,
    )

    onnx_report_path = reports_dir / "onnx_parity_latency.json"
    onnx_report = (
        json.loads(onnx_report_path.read_text(encoding="utf-8"))
        if onnx_report_path.is_file()
        else {}
    )

    payload: dict[str, Any] = {
        "experiment": cfg.experiment.name,
        "model_version": cfg.model.model_version,
        "environment": {
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "ort_version": ort.__version__,
            "ort_intra_threads": 4,
            "warmup_runs": cfg.benchmark.warmup_runs,
        },
        "onnx_parity": onnx_report.get("parity", {}),
        "latency_cpu_summary": onnx_report.get("latency_cpu", {}),
        "residual_error_correlation": {
            "primary_signal": "preconditioned_residual (r_jac)",
            "overall": overall_corr,
            "by_regime": correlation_by_regime,
            "raw_pde_overall": overall_raw_corr,
            "raw_pde_by_regime": raw_correlation_by_regime,
        },
        "resolution_scaling": scaling_records,
        "e2e_router_crosscheck": e2e_check,
        "policy_results": policy_rows,
        "residual_error_scatter": scatter_points,
        "example_far_ood": example_far_ood,
    }

    (reports_dir / "benchmarks_v02.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )

    csv_path = reports_dir / "benchmarks_v02.csv"
    fieldnames = list(policy_rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(policy_rows)

    return payload
