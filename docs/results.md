# SurroGuard v0.2.0 Measured Benchmark Results

All numbers below were measured directly on the local workstation (Windows 11, Intel Core i7-11800H 8C/16T, 15.71 GB RAM, NVIDIA GeForce RTX 3050 Ti Laptop GPU 4 GB VRAM, Python 3.12.9, `onnxruntime 1.32.0`, `ort_intra_threads=4`, `warmup_runs=10`). Full raw outputs reside in [benchmarks_v02.json](../reports/benchmarks_v02.json) and [benchmarks_v02.csv](../reports/benchmarks_v02.csv).

---

## 1. Solver Verification (Method of Manufactured Solutions)

| Grid $N$ | Spacing $h$ | Discrete $L_2$ Error | Relative $L_2$ Error | Convergence Order | Discrete Residual | Solve Time (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 0.032258 | `4.6607e-04` | `9.3214e-04` | - | `3.03e-14` | 2.44 |
| 64 | 0.015873 | `1.1279e-04` | `2.2559e-04` | **2.0007** | `1.29e-13` | 8.25 |
| 128 | 0.007874 | `2.7753e-05` | `5.5505e-05` | **2.0002** | `5.29e-13` | 48.62 |

---

## 2. Surrogate Training & ONNX Runtime Parity / CPU Latency

- **Ensemble (`darcy-unet-ens3-v0.2`):** 3 hard-BC U-Net members trained 70 epochs each on `2,400` samples (RTX 3050 Ti, `batch_size=32`, `lr=0.002`, `lambda_rel_l2=1.0`, `lambda_pde=0.0005`, `510.77 s` total). Best per-member `val_rel_l2`: `0.0236` (@70), `0.0240` (@70), `0.0248` (@68). Combined ensemble `val` `mean_rel_l2 = 0.0193` (`median = 0.0148`), a **1.95x error reduction** over v0.1 (`0.0377`).
- **ONNX FP32 Parity (32 `val` samples):** `mean_max_abs_diff = 3.576e-07`, `std_max_abs_diff = 3.693e-07` (`< 1e-4` PASS, `5.696 MB`).
- **Monotone Gate (`n_val=300`, `n_cal=400`, $\alpha=0.05$):** `Ridge(alpha=1.0, positive=True)` coefficients `[log(r_jac), log(r_pde), log(uq_rel), log(contrast)] = [0.1984, 0.0, 0.2550, 0.1294]`. Quantiles: `surroguard = 1.9551`, `residual_only = 2.0767`, `uq_only = 2.1100`.

| Runtime / Solver (CPU, $64 \times 64$) | Mean (ms) | p50 (ms) | p95 (ms) |
|---|---:|---:|---:|
| PyTorch CPU (`batch=1`) | 29.746 | 27.751 | 45.369 |
| ONNX Runtime CPU (`batch=1`) | 13.680 | 13.214 | 16.985 |
| ONNX Runtime CPU (`batch=16`, per-item) | 8.757 | - | - |
| SciPy `spsolve` (`batch=1`) | 14.046 | 13.966 | 14.807 |

---

## 3. 6-Policy Ablation ($\varepsilon_{\text{tol}} = 0.05$, $\alpha = 0.05$)

| Regime ($n$) | Policy | SLA Violation (%) | Conformal Coverage (%) | Fallback Rate (%) | Effective Speedup | p50 Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| `id` (300) | `surroguard` | **0.67%** | **96.0%** | **15.0%** | 0.948x | 13.869 |
| `id` (300) | `residual_only` | 0.67% | 96.7% | 17.3% | 0.929x | 13.948 |
| `id` (300) | `uq_only` | 0.33% | 97.0% | 17.3% | 0.929x | 13.949 |
| `id` (300) | `surrogate_only` | 4.33% | - | 0.0% | 1.252x | 12.102 |
| `id` (300) | `solver_only` | 0.00% | - | 100.0% | 1.000x | 15.157 |
| `id` (300) | `random_fallback` | 3.56% | - | 15.0% | 1.054x | 12.277 |
| `near_ood` (200) | `surroguard` | **0.00%** | 76.0% | 100.0% | 0.526x | 28.483 |
| `near_ood` (200) | `residual_only` | 0.00% | 50.5% | 100.0% | 0.527x | 28.487 |
| `near_ood` (200) | `uq_only` | 0.00% | 13.5% | 100.0% | 0.527x | 28.485 |
| `near_ood` (200) | `surrogate_only` | 100.00% | - | 0.0% | 1.258x | 11.872 |
| `far_ood` (200) | `surroguard` | **0.00%** | 30.0% | 100.0% | 0.523x | 28.777 |
| `far_ood` (200) | `residual_only` | 0.00% | 100.0% | 100.0% | 0.523x | 28.797 |
| `far_ood` (200) | `uq_only` | 0.00% | 0.0% | 100.0% | 0.523x | 28.806 |
| `far_ood` (200) | `surrogate_only` | 100.00% | - | 0.0% | 1.242x | 12.048 |

### Other Tolerances Highlight ($\varepsilon_{\text{tol}} = 0.02$ and $0.10$)
- **$\varepsilon_{\text{tol}} = 0.10$, `test_id`:** `surroguard` achieves **`0.33%` SLA violation**, **`1.67%` fallback**, and **`1.085x` actual CPU speedup** (`13.684 ms` p50).
- **$\varepsilon_{\text{tol}} = 0.10$, `test_far_ood`:** **`uq_only` suffers `99.00%` silent SLA violations** (`1.0%` fallback because hard-BC ensemble members agree on the wrong interior), whereas **`surroguard` achieves `0.00%` SLA violation** (`100.0%` fallback).
- **$\varepsilon_{\text{tol}} = 0.02$, `test_id`:** `surroguard` achieves **`0.00%` SLA violation** (`83.67%` fallback) vs `32.67%` (`surrogate_only`) and `5.67%` (`random_fallback`).

---

## 4. Residual vs Error Correlation (v0.1 Raw vs v0.2 Jacobi-Preconditioned)

| Signal | Overall Spearman $\rho$ | Overall Pearson $\log_{10} r$ | `id` $\rho$ | `near_ood` $\rho$ | `far_ood` $\rho$ |
|---|---:|---:|---:|---:|---:|
| Raw `r_pde` (unpreconditioned) | 0.8669 | 0.8650 | -0.0352 | 0.2140 | 0.4275 |
| **Jacobi `r_jac` (v0.2 primary)** | **0.9563** | **0.9436** | **0.7372** | 0.0828 | **0.9597** |

---

## 5. Multi-Resolution Latency & Speedup Scaling

Projected gated speedup assumes the measured `test_id` `eps_tol=0.05` fallback rate (`15.0%`).

| Grid (DOFs) | SciPy `spsolve` (ms) | ONNX CPU (ms) | Raw CPU Speedup | Projected Gated CPU | PyTorch GPU (ms) | Raw GPU Speedup | Projected Gated GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `64x64` (4,096) | 14.032 | 11.067 | 1.27x | 1.07x | 14.637 | 0.96x | 0.84x |
| `128x128` (16,384) | 82.479 | 38.349 | **2.15x** | **1.63x** | 17.456 | **4.72x** | **2.77x** |
| `256x256` (65,536) | 560.462 | 140.629 | **3.99x** | **2.49x** | 34.576 | **16.21x** | **4.72x** |

---

## 6. v0.1.0 -> v0.2.0 Summary Comparison

| Metric | v0.1.0 | v0.2.0 |
|---|---:|---:|
| Ensemble `val` Mean Rel $L_2$ | 0.0377 | **0.0193** |
| Risk Proxy Residual Weights | `-0.0826`, `-0.1065` (bug) | **`+0.1984`, `0.0`** (monotone) |
| Primary Residual Overall Spearman $\rho$ | 0.8189 (`r_pde`) | **0.9563** (`r_jac`) |
| `test_id` Fallback Rate ($\varepsilon_{\text{tol}} = 0.05$) | 93.3% | **15.0%** |
| `test_id` Conformal Coverage ($\alpha = 0.05$) | 92.7% | **96.0%** |
| `test_far_ood` SLA Violations ($\varepsilon_{\text{tol}} = 0.10$) | 38.50% | **0.00%** |
| `256x256` GPU Raw Speedup vs `spsolve` | Not measured | **16.21x** |
