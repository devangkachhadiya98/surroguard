# SurroGuard v0.1 Progress Log

Chronological log of verified environment checks, commands executed, and measured outputs.

---

## 1. Environment Inspection (2026-12-14)

- **OS:** Microsoft Windows NT 10.0.26320.0 (Windows 11)
- **CPU:** 11th Gen Intel(R) Core(TM) i7-11800H @ 2.30GHz (8 cores, 16 logical processors)
- **RAM:** 15.71 GB
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU, 4096 MiB VRAM, Driver 621.47
- **Python:** Python 3.12.9 (`py -3.12`), CUDA 12.4 (`torch 2.6.0+cu124`, `torch.cuda.is_available() == True`)
- **Git:** 2.53.0.windows.2
- **Docker / WSL / `uv`:** Not installed on host (`docker`, `uv` not found; WSL1 disabled).

---

## 2. Milestone 1: Core Protocols, `DarcyHeat2D` MMS Verification & Dataset Generation

### MMS Verification (`scripts/verify_solver.py`)
- `N=32` ($h=0.032258$): $L_2$ err = `4.6607e-04`, Rel $L_2$ = `9.3214e-04`, discrete residual = `3.03e-14`, `20.43 ms`
- `N=64` ($h=0.015873$): $L_2$ err = `1.1279e-04`, Rel $L_2$ = `2.2559e-04`, order = **`2.0007`**, discrete residual = `1.29e-13`, `12.82 ms`
- `N=128` ($h=0.007874$): $L_2$ err = `2.7753e-05`, Rel $L_2$ = `5.5505e-05`, order = **`2.0002`**, discrete residual = `5.29e-13`, `90.34 ms`
- Result: **PASSED**

### Deterministic Dataset Splits (`scripts/generate_data.py`)
- `train`: 1,200 ID samples, contrast `[2.00, 19.97]` (median `10.94`), max solver residual `2.31e-11`, sha256 `53546177ddf0a02b...`
- `val`: 250 ID samples, contrast `[2.11, 19.98]` (median `10.42`), max solver residual `9.92e-12`, sha256 `00d33ed722772e31...`
- `cal`: 300 ID samples, contrast `[2.00, 19.93]` (median `11.32`), max solver residual `2.60e-11`, sha256 `fb488596614308e7...`
- `test_id`: 300 ID samples, contrast `[2.00, 19.98]` (median `10.97`), max solver residual `1.07e-11`, sha256 `490ec8c08dde4022...`
- `test_near_ood`: 200 Near-OOD samples, contrast `[30.39, 99.48]` (median `63.40`), max solver residual `7.01e-12`, sha256 `ec504364307e02a1...`
- `test_far_ood`: 200 Far-OOD samples, contrast `[10.46, 276.72]` (median `30.67`), max solver residual `3.03e-11`, sha256 `7e4e49d4263afb61...`
- Split disjointness verified (`0` overlapping sample IDs or `(K, f)` fields).
- Unit tests (`tests/unit/`): `9 passed in 10.43s`.

---

## 3. Milestone 2: 3-Seed U-Net Ensemble Training & ONNX Export (`scripts/train_surrogate.py`)

### Training on NVIDIA GeForce RTX 3050 Ti Laptop GPU (4.0 GB VRAM, `batch_size=32`, 60 epochs/member)
- **Member 0** (best @ epoch 59): `val_rel_l2 = 0.0460`
- **Member 1** (best @ epoch 60): `val_rel_l2 = 0.0446`
- **Member 2** (best @ epoch 58): `val_rel_l2 = 0.0400`
- **3-Member Ensemble (`val` split):** `mean_rel_l2 = 0.0377`, `median_rel_l2 = 0.0312`
- **Total wall-clock training time:** `215.62 s`

### ONNX Runtime Export (`surroguard_ensemble.onnx`, `5.694 MB`, opset 17)
- **FP32 Parity vs PyTorch (32 `val` samples):**
  - `mean_max_abs_diff = 3.576e-07`, `mean_avg_abs_diff = 3.894e-08`
  - `std_max_abs_diff = 3.418e-07`, `std_avg_abs_diff = 3.376e-08`
  - Parity `< 1e-4`: **PASSED**
- **CPU Latency (`ort_intra_threads=4`, `warmup=10`, `runs=50`):**
  - PyTorch CPU (`b=1`): `26.729 ms` mean (`p50=22.210 ms`, `p95=48.975 ms`)
  - ONNX Runtime CPU (`b=1`): `11.722 ms` mean (`p50=11.441 ms`, `p95=15.505 ms`)
  - ONNX Runtime CPU (`b=16`): `128.708 ms` total (`8.044 ms/item`)
  - SciPy `spsolve` (`b=1`, $64 \times 64$): `10.935 ms` mean (`p50=10.501 ms`, `p95=14.016 ms`)
  - *Observation:* On CPU at $64 \times 64$ (4,096 DOFs), single-sample 3-model ensemble ONNX latency (~11.7 ms) is roughly at parity with SuperLU sparse `spsolve` (~10.9 ms), while batched ONNX (`8.04 ms/item`) pulls ahead and solver cost grows super-linearly at $128 \times 128$ (`90.34 ms` in MMS check).

---

## 4. Milestone 3: Risk Proxy, Split Conformal Gate & Hybrid Router (`scripts/calibrate_gate.py`)

- **Anti-leakage check:** Verified `train` (1,200), `val` (250), and `cal` (300) sample IDs are strictly disjoint.
- **ONNX evaluation on `val` & `cal`:** `val_rel_l2_mean = 0.03767`, `cal_rel_l2_mean = 0.03758`.
- **Calibrated Split Conformal Quantiles ($\alpha = 0.05$, $n_{\text{cal}} = 300$):**
  - `surroguard`: `2.1888`
  - `residual_only`: `2.5431`
  - `uq_only`: `2.6042`
- **Unit tests (`tests/unit/test_conformal_gate.py`, `tests/unit/test_router_leakage.py`):** `5 passed in 1.63s`.

---

## 5. Milestone 4: FastAPI Service, SQLite OOD Queue, Prometheus & Streamlit Cockpit

- **Windows DLL Load-Order Fix:** Diagnosed `0xC0000005` Access Violation when `scikit-learn` loaded before `onnxruntime` on Windows; moved `sklearn` imports inside `LogLinearRiskProxy.fit()`, lazy-loaded `torch` inside `PyTorchRunner`, and added `import onnxruntime` in `tests/conftest.py`.
- **Integration Tests (`tests/integration/test_onnx_and_api.py`):** `4 passed in 7.23s` (covers HTTP 503 readiness on missing/corrupt ONNX, HTTP 422 shape/NaN/batch validation, `FAST_PATH` vs `FALLBACK_PATH` routing, SQLite `PENDING` OOD queue insertion, `/api/v1/requests/{id}` & `/api/v1/jobs/{id}`, `/metrics`, real ONNX artifact check, and AST isolation check on `dashboard/app.py`).
- **Live Uvicorn Smoke Test (port 8011, temporary SQLite DB):**
  - `/ready` -> HTTP 200 (`ready=true`, `darcy-unet-ens3-v0.1`)
  - `POST /api/v1/predict` (ID `seed=42`, $\varepsilon_{\text{tol}}=0.05$) -> `FALLBACK_PATH`, `bound=0.0666`, `total_ms=30.108`
  - `POST /api/v1/predict` (Far-OOD `seed=77`, $\varepsilon_{\text{tol}}=0.05$) -> `FALLBACK_PATH`, `bound=0.0967`, `total_ms=26.821`
  - `GET /api/v1/ood-queue?status=PENDING` -> `total=2`
  - `GET /metrics` -> Prometheus `surroguard_requests_total` present
- **Streamlit Dashboard (`dashboard/app.py`):** `py_compile` passed; zero direct ML/physics imports verified by AST test.

---

## 6. Milestone 5: 6-Policy Ablation Benchmark & Figures (`scripts/run_benchmarks.py`)

### Key Measured Highlights ($\varepsilon_{\text{tol}} = 0.05, \alpha = 0.05$, CPU `ort_intra_threads=4`)
- **ID (`test_id`, 300 samples, surrogate mean rel $L_2 = 0.0384$):**
  - `surrogate_only`: `18.00%` SLA violation, `0.0%` fallback, `1.18x` speedup (`11.35 ms` p50)
  - `surroguard`: **`0.33%` SLA violation**, `92.7%` empirical conformal coverage, `93.3%` fallback, `0.53x` (`25.27 ms` p50)
  - At $\varepsilon_{\text{tol}} = 0.10$ on ID: `surroguard` achieves **`3.00%` SLA violation** with **`8.33%` fallback** (`0.967x`, `12.99 ms` p50) vs `uq_only` requiring `16.33%` fallback (`2x` more fallbacks) for the same `3.00%` SLA violation.
- **Near-OOD (`test_near_ood`, 200 samples, surrogate mean rel $L_2 = 0.2824$):**
  - `surrogate_only`: `100.00%` SLA violation; `surroguard`: **`0.00%` SLA violation** (`100.0%` fallback; empirical coverage drops to `5.5%` under shift).
- **Far-OOD (`test_far_ood`, 200 samples, surrogate mean rel $L_2 = 0.6700$):**
  - `surrogate_only`: `100.00%` SLA violation
  - `residual_only`: **`43.50%` SLA violation** (`56.5%` fallback; high-contrast discontinuous inclusions break residual-only gating!)
  - `surroguard`: **`0.00%` SLA violation** (`100.0%` fallback, catching all Far-OOD failures via combined UQ + contrast + residual).
- **Residual vs Error Correlation:** Overall Spearman $\rho = 0.8189$ (Pearson $\log r = 0.8362$); within-regime: ID $\rho = -0.0101$, Near-OOD $\rho = 0.3306$, Far-OOD $\rho = -0.0667$.
- **E2E Router Sequential Cross-Check (50 samples):** ID `e2e_speedup = 0.378x` (`92.0%` fallback); Far-OOD `e2e_speedup = 0.424x` (`100.0%` fallback).
- **Artifacts Generated:** `reports/benchmarks_v01.json`, `reports/benchmarks_v01.csv`, and 5 PNG plots in `reports/figures/`.

---

## 7. Milestone 6: Docker, CI, Documentation & Final Verification Gate

- **Infrastructure & CI Added:** `Dockerfile`, `compose.yaml`, `.github/workflows/ci.yml`, `LICENSE` (MIT).
  - YAML syntax verified for `compose.yaml` and `.github/workflows/ci.yml`.
  - *Honest Environment Note:* Docker Desktop is not installed on this Windows host, so `docker compose up --build` was not executed locally.
- **Documentation Completed:** `README.md`, `docs/architecture.md`, `docs/model_card.md`, `docs/prior_art.md`, `docs/results.md`.
- **Final Post-Edit Verification:**
  - `.venv\Scripts\ruff.exe check .`: **All checks passed!** (0 errors)
  - `.venv\Scripts\pytest.exe -v`: **13 passed in 9.48s** (9 unit tests + 4 integration tests)
  - `.venv\Scripts\python.exe scripts\verify_solver.py`: **PASSED** (orders `2.0007` and `2.0002`, residuals $\le 5.29 \times 10^{-13}$)

---

## 8. v0.2.0 Upgrade: Monotone Risk Proxy, Hard Dirichlet BCs & Scaling Benchmark (2026-12-25)

- **Audit Fixes:** Identified and resolved negative unconstrained Ridge weights (`-0.0826`, `-0.1065`) on raw `r_pde`/`r_bc`, cell-centered vs. node-centered discretization mismatch in `scripts/download_pdebench_darcy.py`, and legend overlap in `conformal_coverage_by_regime.png`.
- **Gate Upgrade:** Added Jacobi-preconditioned residual `r_jac = ||D^-1(A u_hat - b)||_2 / (||u_hat||_2 + 1e-8)`, scale-normalized `uq_rel`, and `Ridge(alpha=1.0, positive=True)`. Overall Spearman correlation with true error rose from `0.8189` to **`0.9563`** (`0.7372` ID, `0.9597` Far-OOD). Fitted coefficients: **`[0.1984, 0.0, 0.2550, 0.1294]`** (all non-negative).
- **Model & Dataset (`configs/darcy_v02.toml`):** Added in-graph hard Dirichlet BC enforcement in `UNet2D.forward`, expanded splits (`2,400` train / `300` val / `400` cal), trained 70 epochs/member on RTX 3050 Ti (`510.77 s`). Ensemble `val` relative $L_2$ dropped from `0.0377` -> **`0.0193`** (median **`0.0148`**). ONNX FP32 parity: `3.576e-07` (`5.696 MB`).
- **Ablation & Scaling (`reports/benchmarks_v02.json`):** ID `eps_tol=0.05` fallback dropped from `93.3%` -> **`15.0%`** (`96.0%` coverage, `0.67%` SLA vio); Far-OOD & Near-OOD hit **`0.00%` SLA violation** across all tolerances (`0.02, 0.05, 0.10`). At `256x256`: `spsolve = 560.46 ms`, `ONNX CPU = 140.63 ms (3.99x)`, `PyTorch GPU = 34.58 ms (16.21x)`.
- **PDEBench 5-Sample Sanity Check:** Re-solving real PDEBench `K` fields with `DarcySparseSolver` yielded `max_res = 3.28e-13` (vs median `0.84` prior mismatch).
- **Tests:** Expanded to **15 passing tests** (10 unit + 5 integration, including monotone weight enforcement, `preconditioned_residual` checks, and exported ONNX hard-BC verification).
