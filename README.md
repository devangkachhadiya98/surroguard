# SurroGuard

[![CI](https://github.com/devangkachhadiya98/surroguard/actions/workflows/ci.yml/badge.svg)](https://github.com/devangkachhadiya98/surroguard/actions/workflows/ci.yml)

**Risk-Gated Neural Surrogate Serving with Automatic Numerical Solver Fallback**

SurroGuard is an ML systems platform for serving trained neural PDE surrogates via ONNX Runtime, verifying every inference prediction *without ground truth* using a **Monotone Zero-Label Physics Residual + Ensemble Uncertainty + Split Conformal Gate**, and automatically falling back to an exact sparse numerical solver (`scipy.sparse.linalg.spsolve`) whenever the calibrated upper error bound exceeds a user-specified tolerance $\varepsilon_{\text{tol}}$. Every fallback event is persisted to an **OOD Capture Queue** in SQLite for downstream active retraining.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Cockpit (HTTP Only)"] -->|POST /api/v1/predict| API["FastAPI REST + Prometheus"]
    API --> ONNX["OnnxRunner (3-Seed Hard-BC U-Net Ensemble)"]
    ONNX -->|mean_field, std_field| Res["DarcyHeat2D Discrete Residual (float64)"]
    Res -->|r_jac, r_pde, uq_rel, contrast| Gate["Monotone SplitConformalGate (Zero-Label)"]
    Gate -->|"U_bound <= eps_tol"| Fast["FAST_PATH: Return Surrogate"]
    Gate -->|"U_bound > eps_tol"| Solver["FallbackDispatcher -> DarcySparseSolver"]
    Solver --> Exact["FALLBACK_PATH: Return Exact Field"]
    Fast --> SQLite["SQLite Audit Log"]
    Exact --> SQLite
    Exact --> OOD["OOD Capture Queue (PENDING)"]
```

Core subsystems are decoupled behind Python `Protocol` interfaces in [protocols.py](src/surroguard/core/protocols.py) (`PhysicsProblem`, `ReferenceSolver`, `SurrogateRunner`, `VerificationGate`, `FallbackDispatcher`, `InspectionRepository`). See [architecture.md](docs/architecture.md) for the Phase 1 -> Phase 3 scaling roadmap.

---

## Measured Key Results (v0.2.0, `darcy-unet-ens3-v0.2`)

- **Solver Verification (MMS):** Spatial convergence orders **`2.0007`** ($N=32\to 64$) and **`2.0002`** ($N=64\to 128$), exact discrete residuals $\le 5.29 \times 10^{-13}$.
- **Surrogate & Hard Dirichlet BCs:** 3-member U-Net ensemble (`5.696 MB` ONNX FP32) with in-graph hard Dirichlet BC enforcement trained on `2,400` samples for 70 epochs/member (RTX 3050 Ti, `510.77 s`). Cuts `val` relative $L_2$ from **`0.0377` (v0.1) -> `0.0193`** (median **`0.0148`**); ONNX FP32 vs PyTorch max abs diff = **`3.58e-07`** (`< 1e-4`).
- **Monotone Zero-Label Gate ($\alpha = 0.05$, $n_{\text{cal}} = 400$):** `Ridge(positive=True)` over `[log(r_jac), log(r_pde), log(uq_rel), log(contrast)]` yields strictly non-negative weights `[0.1984, 0.0, 0.2550, 0.1294]`. Jacobi-preconditioned residual `r_jac` lifts overall Spearman $\rho$ with true error from `0.8189` (v0.1 raw `r_pde`) to **`0.9563`** (`0.7372` on ID, `0.9597` on Far-OOD).
- **Safety & Efficiency Under Distribution Shift:**
  - **In-Distribution (`test_id`, 300, $\varepsilon_{\text{tol}} = 0.05$):** Reduces SLA violations from `4.33%` (`surrogate_only`) to **`0.67%`**, with **`96.0%`** empirical coverage and only **`15.0%` fallback** (down from **`93.3%`** in v0.1, a `6.2x` reduction). At $\varepsilon_{\text{tol}} = 0.10$, achieves **`1.085x` actual CPU speedup at $64 \times 64$** (`1.67%` fallback, `0.33%` violation).
  - **Near-OOD (`test_near_ood`, 200) & Far-OOD (`test_far_ood`, 200):** **`0.00%` SLA violation across all tested tolerances (`0.02, 0.05, 0.10`)**. At $\varepsilon_{\text{tol}} = 0.10$ on Far-OOD, `uq_only` silently fails **`99.00%`** of requests because hard-BC ensemble members agree on the wrong interior, while `surroguard` catches 100% of them via `r_jac`.
- **Multi-Resolution Scaling (`64`, `128`, `256`):** Exact `spsolve` climbs from `14.03 ms` (`64x64`) -> `82.48 ms` (`128x128`) -> **`560.46 ms`** (`256x256`). Surrogate latency scales to **`3.99x` CPU speedup** (`2.49x` projected gated) and **`16.21x` GPU speedup** (`4.72x` projected gated) at `256x256`.

See [results.md](docs/results.md), [model_card.md](docs/model_card.md), and [CHANGELOG.md](CHANGELOG.md) for full measured tables and v0.1 -> v0.2 comparisons.

### Interactive Cockpit & Diagnostic Figures

![SurroGuard Streamlit Cockpit (Far-OOD Fallback)](reports/figures/streamlit_cockpit.png)

![Multi-Resolution Latency and Speedup Scaling](reports/figures/resolution_scaling.png)

![Residual vs Error Diagnostic](reports/figures/residual_vs_error_diagnostic.png)

![Conformal Coverage by Regime](reports/figures/conformal_coverage_by_regime.png)

![Pareto SLA Violation vs Speedup](reports/figures/pareto_sla_vs_speedup.png)

![Far-OOD Fallback Example](reports/figures/example_far_ood_fallback.png)

---

## Reproducible Quickstart

### 1. Local Setup & Pipeline Execution (Python 3.10+ / 3.12)
```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux / macOS:      source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

# 1. Verify exact solver convergence (MMS) & generate deterministic v0.2 datasets
python scripts/verify_solver.py
python scripts/generate_data.py --config configs/darcy_v02.toml

# 2. Train 3-seed hard-BC U-Net ensemble, export ONNX, and verify FP32 parity
python scripts/train_surrogate.py --config configs/darcy_v02.toml

# 3. Fit monotone risk proxy (val) & calibrate split conformal gate (cal)
python scripts/calibrate_gate.py --config configs/darcy_v02.toml

# 4. Run 6-policy ablation & multi-resolution scaling benchmark + generate figures
python scripts/run_benchmarks.py --config configs/darcy_v02.toml
```
*(For NVIDIA GPU training, install the CUDA-enabled PyTorch wheel from pytorch.org before running `pip install -e ".[dev]"`. On Windows without activating the venv, prefix commands with `.venv\Scripts\python.exe`.)*

#### Optional: PDEBench 2D Darcy Flow (10k Dataset)
An optional script downloads real PDEBench `beta=1.0` conductivity fields `K` and re-solves matching ground-truth solutions with `DarcySparseSolver` (avoiding cell-centered vs. node-centered residual mismatch), configured via `configs/darcy_pdebench_10k.toml`:
```bash
python -m pip install -e ".[pdebench]"
python scripts/download_pdebench_darcy.py
```

### 2. Serve API & Interactive Cockpit
```powershell
# Terminal 1: FastAPI service
.venv\Scripts\python.exe -m uvicorn surroguard.api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit cockpit (strict HTTP client)
.venv\Scripts\streamlit.exe run dashboard\app.py --server.port 8501
```

### 3. Tests & Linting
```powershell
.venv\Scripts\ruff.exe check .
.venv\Scripts\ruff.exe format --check .
.venv\Scripts\pytest.exe -v
```

### 4. Docker Compose
`Dockerfile` and `compose.yaml` are provided for containerized deployment (`api` on `:8000`, `dashboard` on `:8501` after generating `artifacts/`):
```bash
docker compose up --build
```
*(Note: Docker Desktop was not installed on the local Windows development host, so container builds are verified via CI and static configuration rather than local execution.)*

---

## API Endpoints

- `POST /api/v1/predict`: Single risk-gated prediction (parametric or raw matrix payload)
- `POST /api/v1/predict/batch`: Bounded batch inference (max 32 items)
- `GET /api/v1/requests` & `GET /api/v1/requests/{request_id}` (alias `/api/v1/jobs/{request_id}`): Audit history & field payloads
- `GET /api/v1/ood-queue`: Captured fallback queue (`PENDING` / `CONSUMED` / `ARCHIVED`)
- `GET /api/v1/benchmarks`: Frozen offline ablation & scaling report (`benchmarks_v02.json`, fallback `benchmarks_v01.json`)
- `GET /api/v1/models`: Active model, ONNX SHA-256, and conformal calibration metadata
- `GET /health`, `GET /ready`, `GET /metrics`: Liveness, artifact-verified readiness (HTTP 503 if missing/corrupt), and Prometheus telemetry

---

## Documentation
- [Changelog](CHANGELOG.md)
- [System Architecture & Scaling Guide](docs/architecture.md)
- [Model Card](docs/model_card.md)
- [Measured Benchmark Results](docs/results.md)
- [Prior Art & Positioning](docs/prior_art.md)
- [Engineering Decisions](docs/decisions.md)
- [Progress Log](docs/progress.md)
