"""Evaluation metrics for accuracy, SLA compliance, conformal coverage, and latency."""

from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr, spearmanr


def relative_l2_error(pred: np.ndarray, target: np.ndarray, eps: float = 1e-8) -> float:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    return float(np.linalg.norm(p - t) / (np.linalg.norm(t) + eps))


def sla_violation_rate(errors: np.ndarray, tolerance_eps: float) -> float:
    arr = np.asarray(errors, dtype=np.float64)
    return float(np.mean(arr > tolerance_eps))


def empirical_coverage(errors: np.ndarray, bounds: np.ndarray) -> float:
    e = np.asarray(errors, dtype=np.float64)
    b = np.asarray(bounds, dtype=np.float64)
    return float(np.mean(e <= b))


def summarize_latencies(ms_values: np.ndarray | list[float]) -> dict[str, float]:
    arr = np.asarray(ms_values, dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "total_ms": 0.0}
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "total_ms": round(float(np.sum(arr)), 3),
    }


def spearman_and_pearson(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size < 3 or np.std(x_arr) < 1e-15 or np.std(y_arr) < 1e-15:
        return {"spearman_rho": 0.0, "pearson_log_r": 0.0}
    sp = spearmanr(x_arr, y_arr)
    pe = pearsonr(np.log10(np.maximum(x_arr, 1e-12)), np.log10(np.maximum(y_arr, 1e-12)))
    return {
        "spearman_rho": round(float(sp.statistic), 4),
        "pearson_log_r": round(float(pe.statistic), 4),
    }
