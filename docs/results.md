# SurroGuard v0.1 Measured Benchmark Results

All numbers below were measured directly on the local workstation (Windows 11, Intel Core i7-11800H 8C/16T, 15.71 GB RAM, NVIDIA GeForce RTX 3050 Ti Laptop GPU 4 GB VRAM, Python 3.12.9, `onnxruntime 1.32.0`, `ort_intra_threads=4`, `warmup_runs=10`). Full raw outputs reside in [benchmarks_v01.json](../reports/benchmarks_v01.json) and [benchmarks_v01.csv](../reports/benchmarks_v01.csv).

---

## 1. Solver Verification (Method of Manufactured Solutions)

| Grid $N$ | Spacing $h$ | Discrete $L_2$ Error | Relative $L_2$ Error | Convergence Order | Discrete Residual | Solve Time (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.032258 | `4.6607e-04` | `9.3214e-04` | - | `3.03e-14` | 20.43 |
| 64 | 0.015873 | `1.1279e-04` | `2.2559e-04` | **2.0007** | `1.29e-13` | 12.82 |
| 128 | 0.007874 | `2.7753e-05` | `5.5505e-05` | **2.0002** | `5.29e-13` | 90.34 |

---

## 2. Surrogate Training & ONNX Runtime Parity / CPU Latency

- **Ensemble (`darcy-unet-ens3-v0.1`):** 3 U-Net members trained 60 epochs each on RTX 3050 Ti (`batch_size=32`, `215.62 s` total). Best per-member `val_rel_l2`: `0.0460`, `0.0446`, `0.0400`. Combined ensemble `val` `mean_rel_l2 = 0.0377` (`median = 0.0312`).
- **ONNX FP32 Parity (32 `val` samples):** `mean_max_abs_diff = 3.576e-07`, `std_max_abs_diff = 3.418e-07` (`< 1e-4` PASS).

| Runtime / Solver (CPU, $64 \times 64$) | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|
| PyTorch CPU (`batch=1`) | 26.729 | 22.210 | 48.975 |
| ONNX Runtime CPU (`batch=1`) | 11.722 | 11.441 | 15.505 |
| ONNX Runtime CPU (`batch=16`, per-item) | 8.044 | - | - |
| SciPy `spsolve` (`batch=1`) | 10.935 | 10.501 | 14.016 |

---

## 3. 6-Policy Ablation ($\varepsilon_{\text{tol}} = 0.05$, $\alpha = 0.05$)

| Regime ($n$) | Policy | SLA Violation (%) | Conformal Coverage (%) | Fallback Rate (%) | Effective Speedup | p50 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| `id` (300) | `surroguard` | **0.33%** | **92.7%** | 93.3% | 0.53x | 25.27 |
| `id` (300) | `residual_only` | 0.00% | 94.7% | 100.0% | 0.51x | 25.74 |
| `id` (300) | `uq_only` | 0.00% | 95.0% | 99.7% | 0.51x | 25.66 |
| `id` (300) | `surrogate_only` | 18.00% | - | 0.0% | 1.18x | 11.35 |
| `id` (300) | `solver_only` | 0.00% | - | 100.0% | 1.00x | 12.98 |
| `id` (300) | `random_fallback` | 1.44% | - | 93.3% | 0.56x | 23.93 |
| `near_ood` (200) | `surroguard` | **0.00%** | 5.5% | 100.0% | 0.51x | 27.90 |
| `near_ood` (200) | `residual_only` | 0.50% | 0.0% | 99.5% | 0.51x | 27.90 |
| `near_ood` (200) | `uq_only` | 0.00% | 42.5% | 100.0% | 0.51x | 27.90 |
| `near_ood` (200) | `surrogate_only` | 100.00% | - | 0.0% | 1.18x | 12.11 |
| `far_ood` (200) | `surroguard` | **0.00%** | 0.0% | 100.0% | 0.51x | 23.05 |
| `far_ood` (200) | `residual_only` | **43.50%** | 0.0% | 56.5% | 0.65x | 20.04 |
| `far_ood` (200) | `uq_only` | 0.00% | 0.0% | 100.0% | 0.51x | 23.05 |
| `far_ood` (200) | `surrogate_only` | 100.00% | - | 0.0% | 1.14x | 10.26 |

At looser tolerance $\varepsilon_{\text{tol}} = 0.10$ on `test_id`:
- `surroguard`: **3.00%** SLA violation at **8.33%** fallback (`0.967x`, `12.99 ms` p50).
- `uq_only`: **3.00%** SLA violation at **16.33%** fallback (`0.894x`, `13.16 ms` p50).
- `residual_only`: **4.00%** SLA violation at **0.00%** fallback.

---

## 4. Residual vs Error Failure Analysis

- **Overall correlation (700 test samples):** Spearman $\rho = 0.8189$, Pearson $\log_{10} r = 0.8362$.
- **Within-regime Spearman $\rho$:** `id = -0.0101`, `near_ood = 0.3306`, `far_ood = -0.0667`.
- **Key Takeaway:** While PDE residual separates macro-regimes, it breaks down within high-contrast discontinuous Far-OOD fields (`residual_only` suffers **43.50% SLA violation** on `test_far_ood` at $\varepsilon_{\text{tol}} = 0.05$). Combining ensemble UQ + conductivity contrast + residual inside `LogLinearRiskProxy` eliminates all silent Far-OOD failures (`0.00%` SLA violation).
