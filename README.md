# SurroGuard

[![CI](https://github.com/devangkachhadiya98/surroguard/actions/workflows/ci.yml/badge.svg)](https://github.com/devangkachhadiya98/surroguard/actions/workflows/ci.yml)

**Risk-Gated Neural Surrogate Serving with Automatic Numerical Solver Fallback**

SurroGuard is an ML systems platform for serving trained neural PDE surrogates via ONNX Runtime, verifying every inference prediction *without ground truth* using a **Zero-Label Physics Residual + Ensemble Uncertainty + Split Conformal Gate**, and automatically falling back to an exact sparse numerical solver (`scipy.sparse.linalg.spsolve`) whenever the calibrated upper error bound exceeds a user-specified tolerance $\varepsilon_{\text{tol}}$. Every fallback event is persisted to an **OOD Capture Queue** in SQLite for downstream active retraining.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Cockpit (HTTP Only)"] -->|POST /api/v1/predict| API["FastAPI REST + Prometheus"]
    API --> ONNX["OnnxRunner (3-Seed U-Net Ensemble)"]
    ONNX -->|mean_field, std_field| Res["DarcyHeat2D Discrete Residual (float64)"]
    Res -->|r_pde, r_bc, UQ, contrast| Gate["SplitConformalGate (Zero-Label)"]
    Gate -->|"U_bound <= eps_tol"| Fast["FAST_PATH: Return Surrogate"]
    Gate -->|"U_bound > eps_tol"| Solver["FallbackDispatcher -> DarcySparseSolver"]
    Solver --> Exact["FALLBACK_PATH: Return Exact Field"]
    Fast --> SQLite["SQLite Audit Log"]
    Exact --> SQLite
    Exact --> OOD["OOD Capture Queue (PENDING)"]
```

Core subsystems are decoupled behind Python `Protocol` interfaces in [protocols.py](src/surroguard/core/protocols.py) (`PhysicsProblem`, `ReferenceSolver`, `SurrogateRunner`, `VerificationGate`, `FallbackDispatcher`, `InspectionRepository`). See [architecture.md](docs/architecture.md) for the Phase 1 -> Phase 3 scaling roadmap.

---

## Measured Key Results (v0.1, $64 \times 64$ `DarcyHeat2D`)

- **Solver Verification (MMS):** Spatial convergence orders **`2.0007`** ($N=32\to 64$) and **`2.0002`** ($N=64\to 128$), exact discrete residuals $\le 5.29 \times 10^{-13}$.
- **Surrogate & ONNX Parity:** 3-member U-Net ensemble (`darcy-unet-ens3-v0.1`, `5.694 MB`) trained on RTX 3050 Ti (`215.62 s`) reaches `val` relative $L_2 = 0.0377$; ONNX Runtime FP32 vs PyTorch max abs diff = **`3.58e-07`** (`< 1e-4`).
- **Safety Under Distribution Shift ($\varepsilon_{\text{tol}} = 0.05, \alpha = 0.05$):**
  - **In-Distribution (`test_id`, 300):** Reduces SLA violations from `18.00%` (`surrogate_only`) to **`0.33%`**, with **`92.7%`** empirical conformal coverage. At $\varepsilon_{\text{tol}} = 0.10$, `surroguard` achieves `3.00%` SLA violation with `8.33%` fallback (`2x` fewer fallbacks than `uq_only`).
  - **Far-OOD (`test_far_ood`, 200 discontinuous inclusions):** `surrogate_only` fails `100.0%` of requests and **`residual_only` fails `43.50%`** silently, whereas **`surroguard` achieves `0.00%` SLA violation**.
- **CPU Latency Nuance ($64 \times 64$):** Single-sample ONNX CPU inference (`11.72 ms` mean) is near parity with direct SuperLU `spsolve` (`10.94 ms` mean) at 4,096 DOFs, while batched ONNX drops to `8.04 ms/item` (`b=16`) and `spsolve` climbs to `90.34 ms` at $128 \times 128$. See [results.md](docs/results.md) and [model_card.md](docs/model_card.md) for full measured tables.

### Diagnostic Figures

![Pareto SLA Violation vs Speedup](reports/figures/pareto_sla_vs_speedup.png)

![Residual vs Error Diagnostic](reports/figures/residual_vs_error_diagnostic.png)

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

# 1. Verify exact solver convergence (MMS) & generate deterministic datasets
python scripts/verify_solver.py
python scripts/generate_data.py

# 2. Train 3-seed U-Net ensemble, export ONNX, and verify FP32 parity
python scripts/train_surrogate.py

# 3. Fit risk proxy (val) & calibrate split conformal gate (cal)
python scripts/calibrate_gate.py

# 4. Run 6-policy ablation benchmark & regenerate figures
python scripts/run_benchmarks.py
```
*(For NVIDIA GPU training, install the CUDA-enabled PyTorch wheel from pytorch.org before running `pip install -e ".[dev]"`. On Windows without activating the venv, prefix commands with `.venv\Scripts\python.exe`.)*

#### Optional: PDEBench 2D Darcy Flow (10k Dataset)
An optional script downloads and prepares 10,000 samples (real PDEBench `beta=1.0` ID splits plus exact-solver Near-OOD/Far-OOD stress splits) configured via `configs/darcy_pdebench_10k.toml`:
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
- `GET /api/v1/benchmarks`: Frozen offline ablation report
- `GET /api/v1/models`: Active model, ONNX SHA-256, and conformal calibration metadata
- `GET /health`, `GET /ready`, `GET /metrics`: Liveness, artifact-verified readiness (HTTP 503 if missing/corrupt), and Prometheus telemetry

---

## Documentation
- [System Architecture & Scaling Guide](docs/architecture.md)
- [Model Card](docs/model_card.md)
- [Measured Benchmark Results](docs/results.md)
- [Prior Art & Positioning](docs/prior_art.md)
- [Engineering Decisions](docs/decisions.md)
- [Progress Log](docs/progress.md)
