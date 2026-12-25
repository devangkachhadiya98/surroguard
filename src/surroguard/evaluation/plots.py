"""Publication-grade Matplotlib figures for SurroGuard benchmark evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from surroguard.core.config import resolve_repo_root

POLICY_STYLES = {
    "surroguard": ("SurroGuard (Conformal)", "#16a34a", "o", 110),
    "residual_only": ("Residual-Only Gate", "#2563eb", "s", 80),
    "uq_only": ("UQ-Only Gate", "#9333ea", "^", 80),
    "random_fallback": ("Random Fallback", "#f59e0b", "D", 75),
    "surrogate_only": ("Surrogate-Only", "#dc2626", "X", 95),
    "solver_only": ("Solver-Only", "#374151", "P", 95),
}


def generate_all_plots(
    benchmark_payload: dict[str, Any],
    reports_dir: str | Path | None = None,
) -> list[Path]:
    root = resolve_repo_root()
    rep_dir = Path(reports_dir) if reports_dir else (root / "reports")
    fig_dir = rep_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.dpi": 160,
        }
    )

    saved: list[Path] = []
    rows = benchmark_payload["policy_results"]

    # 1. Pareto Plot: SLA Violation Rate vs Effective Speedup at tol=0.05 across 3 regimes
    tol_target = 0.05
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, (reg, reg_title) in zip(
        axes,
        [
            ("id", "In-Distribution (test_id)"),
            ("near_ood", "Near-OOD (test_near_ood)"),
            ("far_ood", "Far-OOD (test_far_ood)"),
        ],
        strict=True,
    ):
        sub = [
            r for r in rows if r["regime"] == reg and abs(r["tolerance_eps"] - tol_target) < 1e-9
        ]
        for pol, (label, color, marker, size) in POLICY_STYLES.items():
            pts = [r for r in sub if r["policy"] == pol]
            if not pts:
                continue
            r0 = pts[0]
            ax.scatter(
                r0["effective_speedup"],
                r0["sla_violation_rate"] * 100.0,
                label=label if reg == "id" else None,
                color=color,
                marker=marker,
                s=size,
                edgecolors="black",
                linewidths=0.6,
                zorder=4,
            )
        ax.set_title(reg_title)
        ax.set_xlabel("Effective End-to-End Speedup (x)")
        ax.axhline(5.0, color="#6b7280", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[0].set_ylabel("SLA Violation Rate (%) [err > 0.05]")
    fig.legend(loc="upper center", bbox_to_anchor=(0.5, 1.06), ncol=3, frameon=True)
    fig.suptitle(
        "Policy Pareto Trade-off: Accuracy Safety vs Speedup (ε_tol = 0.05, α = 0.05)", y=1.13
    )
    fig.tight_layout()
    p1 = fig_dir / "pareto_sla_vs_speedup.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Residual vs True Error & Conformal Bound vs True Error Diagnostic
    scatter = benchmark_payload.get("residual_error_scatter", [])
    if scatter:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
        reg_colors = {"id": "#2563eb", "near_ood": "#f59e0b", "far_ood": "#dc2626"}
        for reg in ("id", "near_ood", "far_ood"):
            pts = [s for s in scatter if s["regime"] == reg]
            if not pts:
                continue
            x_key = (
                "preconditioned_residual" if "preconditioned_residual" in pts[0] else "pde_residual"
            )
            ax1.scatter(
                [p[x_key] for p in pts],
                [p["true_rel_l2"] for p in pts],
                s=16,
                alpha=0.55,
                color=reg_colors[reg],
                label=reg,
            )
            ax2.scatter(
                [p["conformal_bound"] for p in pts],
                [p["true_rel_l2"] for p in pts],
                s=16,
                alpha=0.55,
                color=reg_colors[reg],
                label=reg,
            )
        ax1.set_xscale("log")
        ax1.set_yscale("log")
        rho = benchmark_payload["residual_error_correlation"]["overall"]["spearman_rho"]
        ax1.set_title(f"Jacobi-Preconditioned Residual vs True Rel L2 Error (Spearman ρ={rho:.3f})")
        ax1.set_xlabel("Dimensionless Preconditioned Residual r_jac")
        ax1.set_ylabel("True Relative L2 Error e(x)")
        ax1.legend()

        ax2.set_xscale("log")
        ax2.set_yscale("log")
        lims = [1e-3, 5.0]
        ax2.plot(lims, lims, "k--", linewidth=1.2, label="y = x (Bound = True Error)")
        ax2.set_title("SurroGuard Conformal Bound Û vs True Rel L2 Error")
        ax2.set_xlabel("Calibrated Upper Bound Û_{0.95}(x)")
        ax2.set_ylabel("True Relative L2 Error e(x)")
        ax2.legend()
        fig.tight_layout()
        p2 = fig_dir / "residual_vs_error_diagnostic.png"
        fig.savefig(p2, bbox_inches="tight")
        plt.close(fig)
        saved.append(p2)

    # 3. Empirical Conformal Coverage across Regimes
    sg_rows = [
        r
        for r in rows
        if r["policy"] == "surroguard" and abs(r["tolerance_eps"] - tol_target) < 1e-9
    ]
    if sg_rows:
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        regimes = [r["regime"] for r in sg_rows]
        covs = [r["empirical_coverage"] * 100.0 for r in sg_rows]
        fbs = [r["fallback_rate"] * 100.0 for r in sg_rows]
        x = np.arange(len(regimes))
        w = 0.36
        ax.bar(x - w / 2, covs, width=w, label="Empirical Coverage (%)", color="#16a34a")
        ax.bar(x + w / 2, fbs, width=w, label="Fallback Rate (%)", color="#2563eb")
        ax.axhline(
            95.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Nominal 1 - α = 95%"
        )
        ax.set_xticks(x)
        ax.set_xticklabels(["ID", "Near-OOD", "Far-OOD"])
        ax.set_ylim(0, 118)
        ax.set_ylabel("Percentage (%)")
        ax.set_title("Conformal Coverage & Fallback Adaptation Under Distribution Shift", pad=28)
        for idx, (c, fb) in enumerate(zip(covs, fbs, strict=True)):
            ax.text(idx - w / 2, c + 1.8, f"{c:.1f}%", ha="center", fontsize=9)
            ax.text(idx + w / 2, fb + 1.8, f"{fb:.1f}%", ha="center", fontsize=9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=True)
        fig.tight_layout()
        p3 = fig_dir / "conformal_coverage_by_regime.png"
        fig.savefig(p3, bbox_inches="tight")
        plt.close(fig)
        saved.append(p3)

    # 4. Training Curves (if training_history.json exists)
    th_path = rep_dir / "training_history.json"
    if th_path.is_file():
        th = json.loads(th_path.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(8.0, 4.3))
        for m in th["members"]:
            epochs = [e["epoch"] for e in m["history"]]
            val_rel = [e["val_rel_l2"] for e in m["history"]]
            ax.plot(
                epochs,
                val_rel,
                label=f"Member {m['member_idx']} (best={m['best_val_rel_l2']:.4f})",
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Validation Relative L2 Error")
        ens_mean = th["ensemble_val_rel_l2_mean"]
        ax.set_title(f"3-Seed U-Net Ensemble Learning Curves (Ens Val Rel L2 = {ens_mean:.4f})")
        ax.legend()
        fig.tight_layout()
        p4 = fig_dir / "training_curves.png"
        fig.savefig(p4, bbox_inches="tight")
        plt.close(fig)
        saved.append(p4)

    # 5. Far-OOD Example Fallback 4-panel visual
    ex = benchmark_payload.get("example_far_ood")
    if ex:
        fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
        panels = [
            (np.log10(np.asarray(ex["K"])), "log10 Conductivity K", "viridis"),
            (np.asarray(ex["surrogate_field"]), "Surrogate û (Failed)", "RdBu_r"),
            (np.asarray(ex["exact_field"]), "Fallback Exact u", "RdBu_r"),
            (np.log10(np.asarray(ex["residual_map"]) + 1e-10), "log10 |Aû - b| Residual", "magma"),
        ]
        for ax, (arr, title, cmap) in zip(axes, panels, strict=True):
            im = ax.imshow(arr, origin="lower", cmap=cmap)
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(
            f"Far-OOD Fallback Sample ({ex['sample_id']}): "
            f"Surrogate Rel L2={ex['surrogate_rel_l2']:.3f}, "
            f"r_pde={ex['pde_residual']:.3e}, contrast={ex['contrast_ratio']:.1f}x",
            y=1.03,
        )
        fig.tight_layout()
        p5 = fig_dir / "example_far_ood_fallback.png"
        fig.savefig(p5, bbox_inches="tight")
        plt.close(fig)
        saved.append(p5)

    # 6. Multi-resolution Latency & Speedup Scaling
    scaling = benchmark_payload.get("resolution_scaling", [])
    if scaling:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
        grids = [f"{r['grid_size']}x{r['grid_size']}" for r in scaling]
        x_pos = np.arange(len(grids))
        sol_ms = [r["scipy_spsolve_ms"] for r in scaling]
        onnx_ms = [r["onnx_cpu_b1_ms"] for r in scaling]
        gpu_ms = [r["pytorch_gpu_b1_ms"] for r in scaling]

        ax1.plot(x_pos, sol_ms, marker="s", linewidth=2.0, color="#374151", label="SciPy spsolve")
        ax1.plot(
            x_pos, onnx_ms, marker="o", linewidth=2.0, color="#2563eb", label="ONNX Runtime (CPU)"
        )
        if all(v is not None for v in gpu_ms):
            ax1.plot(
                x_pos,
                gpu_ms,
                marker="^",
                linewidth=2.0,
                color="#16a34a",
                label="PyTorch Ensemble (GPU)",
            )
        ax1.set_yscale("log")
        ax1.set_xticks(x_pos)
        ax1.set_xticklabels(grids)
        ax1.set_xlabel("Grid Resolution")
        ax1.set_ylabel("Mean Inference / Solve Latency (ms, log scale)")
        ax1.set_title("Latency Scaling: Exact Sparse Solver vs Surrogate")
        ax1.legend()

        onnx_sp = [r["onnx_cpu_speedup"] for r in scaling]
        gpu_sp = [r["pytorch_gpu_speedup"] for r in scaling]
        w = 0.34
        ax2.bar(x_pos - w / 2, onnx_sp, width=w, color="#2563eb", label="ONNX CPU vs spsolve")
        if all(v is not None for v in gpu_sp):
            ax2.bar(x_pos + w / 2, gpu_sp, width=w, color="#16a34a", label="PyTorch GPU vs spsolve")
            for idx, v in enumerate(gpu_sp):
                ax2.text(idx + w / 2, v + 0.5, f"{v:.1f}x", ha="center", fontsize=9)
        for idx, v in enumerate(onnx_sp):
            ax2.text(idx - w / 2, v + 0.5, f"{v:.1f}x", ha="center", fontsize=9)
        ax2.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.2, label="Break-even (1.0x)")
        ax2.set_xticks(x_pos)
        ax2.set_xticklabels(grids)
        ax2.set_xlabel("Grid Resolution")
        ax2.set_ylabel("Speedup vs SciPy spsolve (x)")
        ax2.set_title("Single-Sample Speedup Across Grid Resolutions")
        ax2.legend()
        fig.tight_layout()
        p6 = fig_dir / "resolution_scaling.png"
        fig.savefig(p6, bbox_inches="tight")
        plt.close(fig)
        saved.append(p6)

    return saved
