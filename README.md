# SurroGuard

Risk-gated neural PDE surrogate serving with monotone physics verification and automatic exact sparse solver fallback.

[![CI](https://img.shields.io/github/actions/workflow/status/devangkachhadiya98/surroguard/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/devangkachhadiya98/surroguard/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.2.0-2563eb?style=flat-square)](https://github.com/devangkachhadiya98/surroguard/releases/tag/v0.2.0)
[![Stack](https://img.shields.io/badge/Python_3.10%2B-PyTorch_%C2%B7_ONNX-1e293b?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-0f766e?style=flat-square)](LICENSE)

[Results](#measured-results) · [Architecture](#architecture) · [Quickstart](#quickstart) · [API](#api) · [Docs](#documentation)

![SurroGuard Streamlit Cockpit](reports/figures/streamlit_cockpit.png)

## Overview

Neural PDE surrogates can fail silently when deployed on unseen geometries or high-contrast materials. SurroGuard wraps an ONNX surrogate with a zero-label verification layer before returning any field:

- **Monotone conformal risk gate:** Combines a Jacobi-preconditioned discrete residual (`r_jac`), raw PDE residual (`r_pde`), scale-normalized ensemble uncertainty (`uq_rel`), and conductivity contrast via `Ridge(positive=True)` so higher physics violation or uncertainty never lowers the error bound.
- **Hard-BC surrogate with exact fallback:** Serves a 3-seed U-Net ensemble (`darcy-unet-ens3-v0.2`, exact Dirichlet boundaries enforced in-graph) and routes high-risk requests to `scipy.sparse.linalg.spsolve` whenever the calibrated upper bound exceeds tolerance $\varepsilon_{\text{tol}}$.
- **Production serving & observability:** Exposes a protocol-decoupled FastAPI service, SQLite WAL audit log, `PENDING` OOD capture queue for retraining, Prometheus `/metrics`, and an HTTP-isolated Streamlit cockpit.

## Measured Results

All numbers below are measured directly from `v0.2.0` (`configs/darcy_v02.toml`, RTX 3050 Ti / i7-11800H).

| Benchmark | Measured Result |
| :--- | :--- |
| **MMS Solver Convergence** | Orders `2.0007` ($32\to 64$) and `2.0002` ($64\to 128$), residuals $\le 5.29 \times 10^{-13}$ |
| **Surrogate & ONNX Parity** | Ensemble `val` Rel $L_2$ **`0.0193`** (median `0.0148`, down from `0.0377` in v0.1); FP32 max diff `3.58e-07` (`5.696 MB`) |
| **Risk Signal Correlation** | Jacobi `r_jac` overall Spearman **$\rho = 0.9563$** (`0.7372` ID, `0.9597` Far-OOD); weights `[0.1984, 0.0, 0.2550, 0.1294]` |
| **In-Distribution (`test_id`, $\varepsilon_{\text{tol}}=0.05$)** | SLA violations `4.33% -> 0.67%`, **`15.0%` fallback** (down from `93.3%`), **`96.0%`** conformal coverage |
| **Shift Safety (`near_ood` / `far_ood`)** | **`0.00%` SLA violations** across $\varepsilon_{\text{tol}} \in \{0.02, 0.05, 0.10\}$ (vs. `99.0%` silent failure for `uq_only` at Far-OOD $\varepsilon_{\text{tol}}=0.10$) |
| **Resolution Scaling (`256x256`)** | `spsolve` `560.5 ms` vs. ONNX CPU `140.6 ms` (**`3.99x`**) and PyTorch GPU `34.6 ms` (**`16.21x`**) |

![Multi-Resolution Latency and Speedup Scaling](reports/figures/resolution_scaling.png)

<details>
<summary>Diagnostic figures (residual correlation, conformal coverage, Pareto trade-off, Far-OOD trace)</summary>

<br/>

![Residual vs Error Diagnostic](reports/figures/residual_vs_error_diagnostic.png)

![Conformal Coverage by Regime](reports/figures/conformal_coverage_by_regime.png)

![Pareto SLA Violation vs Speedup](reports/figures/pareto_sla_vs_speedup.png)

![Far-OOD Fallback Example](reports/figures/example_far_ood_fallback.png)

</details>

## Architecture

```mermaid
flowchart LR
    UI["Streamlit UI (HTTP)"] --> API["FastAPI + Prometheus"]
    API --> ONNX["OnnxRunner (Hard-BC Ensemble)"]
    ONNX --> Res["DarcyHeat2D Residual (float64)"]
    Res --> Gate["Monotone SplitConformalGate"]
    Gate -->|"U <= eps"| Fast["FAST_PATH"]
    Gate -->|"U > eps"| Solver["DarcySparseSolver (spsolve)"]
    Solver --> Exact["FALLBACK_PATH + OOD Queue"]
    Fast --> DB["SQLite Audit Log"]
    Exact --> DB
```

Subsystems are decoupled behind `@runtime_checkable` Python `Protocol` interfaces in [protocols.py](src/surroguard/core/protocols.py) so solvers, surrogates, dispatchers, and storage backends can be swapped without modifying routing or API code. See [docs/architecture.md](docs/architecture.md).

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

# Verify solver, generate data, train ensemble, calibrate gate, and run benchmarks
python scripts/verify_solver.py
python scripts/generate_data.py --config configs/darcy_v02.toml
python scripts/train_surrogate.py --config configs/darcy_v02.toml
python scripts/calibrate_gate.py --config configs/darcy_v02.toml
python scripts/run_benchmarks.py --config configs/darcy_v02.toml

# Run API and Streamlit cockpit (separate terminals)
uvicorn surroguard.api.main:app --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py --server.port 8501

# Lint, format check, and test
ruff check . && ruff format --check . && pytest -v
```

<details>
<summary>Optional: PDEBench 10k dataset, CUDA GPU training & Docker Compose</summary>

- **GPU Training:** Install the CUDA-enabled PyTorch wheel from pytorch.org before running `pip install -e ".[dev]"`.
- **PDEBench 2D Darcy Flow (`10k`):** Downloads real PDEBench `beta=1.0` conductivity fields `K` and re-solves matching ground-truth fields with `DarcySparseSolver` (avoiding cell-centered vs. node-centered mismatch):
  ```bash
  python -m pip install -e ".[pdebench]"
  python scripts/download_pdebench_darcy.py
  ```
- **Docker Compose:** Provided via `Dockerfile` and `compose.yaml` (`api` on `:8000`, `dashboard` on `:8501` after generating `artifacts/`):
  ```bash
  docker compose up --build
  ```
  *(Container builds are verified via static config and CI; Docker Desktop was not installed on the local Windows host.)*

</details>

## API

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/v1/predict` | Single risk-gated prediction (parametric or raw matrix payload) |
| `POST /api/v1/predict/batch` | Bounded batch inference (max 32 items) |
| `GET /api/v1/requests` | Recent audit records; `/{request_id}` (alias `/api/v1/jobs/{id}`) returns field payloads |
| `GET /api/v1/ood-queue` | Captured fallback samples (`PENDING` / `CONSUMED` / `ARCHIVED`) |
| `GET /api/v1/benchmarks` | Frozen ablation and multi-resolution scaling report (`benchmarks_v02.json`) |
| `GET /api/v1/models` | Active model version, ONNX SHA-256, and conformal calibration metadata |
| `GET /health`, `/ready`, `/metrics` | Liveness, artifact-verified readiness (HTTP 503 if missing), and Prometheus metrics |

## Documentation

[Changelog](CHANGELOG.md) · [Architecture](docs/architecture.md) · [Model Card](docs/model_card.md) · [Results](docs/results.md) · [Prior Art](docs/prior_art.md) · [Decisions](docs/decisions.md) · [Progress Log](docs/progress.md) · [MIT License](LICENSE)
