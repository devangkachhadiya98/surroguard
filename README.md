# SurroGuard

Risk-gated neural PDE surrogate serving with monotone physics verification and automatic exact sparse solver fallback.

[![CI](https://img.shields.io/github/actions/workflow/status/devangkachhadiya98/surroguard/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/devangkachhadiya98/surroguard/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.2.0-2563eb?style=flat-square)](https://github.com/devangkachhadiya98/surroguard/releases/tag/v0.2.0)
[![Stack](https://img.shields.io/badge/Python_3.10%2B-PyTorch_%C2%B7_ONNX-1e293b?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-0f766e?style=flat-square)](LICENSE)

[Results](#measured-results) · [Diagnostics](#diagnostic-figures) · [Architecture](#architecture) · [Quickstart](#quickstart) · [API](#api) · [Docs](#documentation)

![SurroGuard Streamlit Cockpit](reports/figures/streamlit_cockpit.png)

## Why I Built It

Neural PDE surrogates are fast until an unseen geometry or conductivity shift causes a smooth, plausible, *silently wrong* field. SurroGuard started as a personal research prototype to wrap a fast surrogate with a real physics check, and grew into an end-to-end serving, auditing, and active-retraining pipeline for trustworthy scientific AI.

- **Stops silent OOD failures:** Pure uncertainty gates (`uq_only`) hit **99.0% Far-OOD SLA violations** at $\varepsilon_{\text{tol}} = 0.10$. SurroGuard combines Jacobi-preconditioned `float64` residuals (`r_jac`), raw PDE residual (`r_pde`), `uq_rel`, and contrast into **0.00% Far-OOD violations** across every tested tolerance.
- **Monotone conformal guarantees:** Fitting with `Ridge(positive=True)` ensures higher physics violation or uncertainty can never lower the calibrated error bound.
- **Hard-BC speed without compromise:** In-graph Dirichlet BCs cut ensemble `val` Rel $L_2$ from `0.0377` to `0.0193`, dropping ID fallback (`tol=0.05`) from **`93.3%` to `15.0%`** with **`16.21x` GPU / `3.99x` CPU** speedup at `256x256`.
- **Production-style serving stack:** Protocol-decoupled FastAPI service, SQLite WAL audit log, `PENDING` OOD capture queue, Prometheus `/metrics`, and HTTP-isolated Streamlit UI.

## Measured Results

Measured directly from `v0.2.0` (`configs/darcy_v02.toml`, RTX 3050 Ti / i7-11800H).

| Benchmark | Result |
| :--- | :--- |
| **MMS Solver Convergence** | Orders `2.0007` ($32\to 64$) & `2.0002` ($64\to 128$), residuals $\le 5.29 \times 10^{-13}$ |
| **Surrogate & ONNX Parity** | Ensemble `val` Rel $L_2$ **`0.0193`** (median `0.0148`); FP32 max diff `3.58e-07` (`5.696 MB`) |
| **Risk Signal Correlation** | Jacobi `r_jac` overall Spearman **$\rho = 0.9563$** (`0.7372` ID, `0.9597` Far-OOD); weights `[0.1984, 0.0, 0.2550, 0.1294]` |
| **In-Distribution (`test_id`, $\varepsilon_{\text{tol}}=0.05$)** | SLA violations `4.33% -> 0.67%`, **`15.0%` fallback**, **`96.0%`** conformal coverage |
| **Shift Safety (`near_ood` / `far_ood`)** | **`0.00%` SLA violations** for $\varepsilon_{\text{tol}} \in \{0.02, 0.05, 0.10\}$ |
| **Resolution Scaling (`256x256`)** | `spsolve` `560.5 ms` vs. ONNX CPU `140.6 ms` (**`3.99x`**) & PyTorch GPU `34.6 ms` (**`16.21x`**) |

## Diagnostic Figures

<table>
  <tr>
    <td colspan="2"><img src="reports/figures/example_far_ood_fallback.png" alt="Far-OOD Fallback Example" /><p align="center"><sub>Far-OOD Shift Caught Live · surrogate fails (Rel L2 0.741), residual spikes, exact spsolve takes over</sub></p></td>
  </tr>
  <tr>
    <td width="50%"><img src="reports/figures/resolution_scaling.png" alt="Resolution Scaling" /><p align="center"><sub>Resolution Scaling · 16.21x GPU & 3.99x CPU speedup at 256x256</sub></p></td>
    <td width="50%"><img src="reports/figures/pareto_sla_vs_speedup.png" alt="Pareto Trade-off" /><p align="center"><sub>Policy Pareto Trade-off · 0.00% Far-OOD violations vs. 99.0% for uq_only</sub></p></td>
  </tr>
  <tr>
    <td width="50%"><img src="reports/figures/residual_vs_error_diagnostic.png" alt="Residual vs Error Diagnostic" /><p align="center"><sub>Jacobi Residual Correlation · Spearman ρ = 0.9563 across ID & OOD regimes</sub></p></td>
    <td width="50%"><img src="reports/figures/conformal_coverage_by_regime.png" alt="Conformal Coverage by Regime" /><p align="center"><sub>Split-Conformal Coverage · 96.0% ID coverage with monotone Ridge(positive=True)</sub></p></td>
  </tr>
</table>

## Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
  <img alt="SurroGuard risk-gated neural PDE serving pipeline" src="docs/assets/architecture-light.svg" />
</picture>

- `@runtime_checkable` Python `Protocol` interfaces in [protocols.py](src/surroguard/core/protocols.py) let solvers, surrogates, and storage swap cleanly without touching API routing.
- ONNX runs in FP32, residuals verify strictly in `float64`, and every fallback queues into SQLite `PENDING` OOD storage for retraining.
- **Next up:** Transient heat conduction and linear elasticity PDEs, automated active-retraining loops, and FNO backbones.

## Quickstart

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1  |  Linux/macOS: source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev]"

python scripts/verify_solver.py
python scripts/generate_data.py --config configs/darcy_v02.toml
python scripts/train_surrogate.py --config configs/darcy_v02.toml
python scripts/calibrate_gate.py --config configs/darcy_v02.toml
python scripts/run_benchmarks.py --config configs/darcy_v02.toml

# Run API + Streamlit cockpit (separate terminals) and test suite
uvicorn surroguard.api.main:app --host 127.0.0.1 --port 8000
streamlit run dashboard/app.py --server.port 8501
ruff check . && ruff format --check . && pytest -v
```

<details>
<summary>Optional: PDEBench 10k dataset, CUDA training & Docker Compose</summary>

- **GPU Training:** Install the CUDA PyTorch wheel from pytorch.org before `pip install -e ".[dev]"`.
- **PDEBench 2D Darcy (`10k`):** Re-solves ground truth with `DarcySparseSolver` to avoid cell-vs-node mismatch:
  `python -m pip install -e ".[pdebench]" && python scripts/download_pdebench_darcy.py`
- **Docker Compose:** `docker compose up --build` (serves `:8000` API and `:8501` dashboard after generating `artifacts/`).

</details>

## API

| Endpoint | Purpose |
| :--- | :--- |
| `POST /api/v1/predict` · `/batch` | Single or bounded batch (max 32) risk-gated inference |
| `GET /api/v1/requests` · `/{id}` | Audit log and served field payloads |
| `GET /api/v1/ood-queue` | Captured fallback samples (`PENDING` / `CONSUMED` / `ARCHIVED`) |
| `GET /api/v1/benchmarks` · `/models` | Frozen `v0.2.0` benchmarks, model SHA-256 & calibration metadata |
| `GET /health` · `/ready` · `/metrics` | Liveness, artifact-checked readiness & Prometheus metrics |

## Documentation

[Changelog](CHANGELOG.md) · [Architecture](docs/architecture.md) · [Model Card](docs/model_card.md) · [Results](docs/results.md) · [Prior Art](docs/prior_art.md) · [Decisions](docs/decisions.md) · [MIT License](LICENSE)
