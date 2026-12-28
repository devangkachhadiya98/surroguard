# SurroGuard

Risk-gated neural PDE surrogate serving with monotone physics verification and automatic exact sparse solver fallback.

[![CI](https://img.shields.io/github/actions/workflow/status/devangkachhadiya98/surroguard/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/devangkachhadiya98/surroguard/actions/workflows/ci.yml)
[![Release](https://img.shields.io/badge/release-v0.2.0-2563eb?style=flat-square)](https://github.com/devangkachhadiya98/surroguard/releases/tag/v0.2.0)
[![Stack](https://img.shields.io/badge/Python_3.10%2B-PyTorch_%C2%B7_ONNX-1e293b?style=flat-square)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-0f766e?style=flat-square)](LICENSE)

[The Story](#the-story--why-it-exists) · [Why SurroGuard](#why-surroguard-over-uncertainty-only-surrogates) · [Results](#measured-results) · [Architecture](#architecture) · [Quickstart](#quickstart) · [API](#api)

![SurroGuard Streamlit Cockpit](reports/figures/streamlit_cockpit.png)

## The Story & Why It Exists

Neural surrogates for PDEs are impressively fast, right up until they encounter an unseen geometry or high-contrast material and quietly hand back a smooth, plausible-looking, completely wrong field. In computational mechanics and engineering simulation, silent error is far worse than being slow.

SurroGuard started as a personal research prototype to wrap a fast surrogate with an actual *physics check* instead of blindly trusting model confidence. From that initial idea, it evolved into a complete, reproducible serving and evaluation pipeline: a 3-seed Hard-BC U-Net ensemble exported to ONNX, a Jacobi-preconditioned `float64` residual gate calibrated with monotone conformal bounds, an exact `spsolve` fallback, an OOD capture queue for future retraining, Prometheus observability, and a live Streamlit cockpit. It continues to evolve as a testbed for trustworthy scientific AI.

## Why SurroGuard Over Uncertainty-Only Surrogates

- **Catches silent failures when ensembles agree on the wrong answer:** Pure ensemble-variance gates (`uq_only`) hit **99.0% silent SLA violations** on Far-OOD shift at $\varepsilon_{\text{tol}} = 0.10$. SurroGuard combines physics residuals (`r_jac`, `r_pde`), scale-normalized uncertainty (`uq_rel`), and contrast into a monotone gate that achieves **0.00% Far-OOD SLA violations** across all tested tolerances.
- **Monotone calibration prevents unsafe shortcuts:** Fitting the error-bound model with `Ridge(positive=True)` guarantees higher physics violation or higher uncertainty can *never* lower the predicted error bound.
- **Hard boundary conditions & real speedup:** Enforcing exact Dirichlet BCs inside the network cut ensemble `val` Rel $L_2$ from `0.0377` to `0.0193`, cutting ID fallback (`tol=0.05`) from **`93.3%` down to `15.0%`** while delivering **`16.21x` GPU** and **`3.99x` CPU** speedup at `256x256`.
- **Production-ready guardrails, not just a notebook:** Protocol-decoupled FastAPI service, SQLite WAL audit log, automatic OOD sample queueing, Prometheus `/metrics`, and an HTTP-isolated UI.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-light.svg" />
  <img alt="SurroGuard risk-gated neural PDE serving pipeline" src="docs/assets/architecture-light.svg" />
</picture>

- **Swappable protocols:** Every component is decoupled behind `@runtime_checkable` Python `Protocol` interfaces in [protocols.py](src/surroguard/core/protocols.py), so solvers, surrogates, dispatchers, and storage can be swapped without changing routing or API code.
- **Exact `float64` verification:** ONNX runs fast in FP32, then residuals are checked strictly in `float64` against the exact discrete PDE operator before choosing `FAST_PATH` or `FALLBACK_PATH`.
- **Continuous feedback loop:** Every fallback automatically records the input into a `PENDING` SQLite OOD queue ready for active retraining. See [docs/architecture.md](docs/architecture.md).

## Where It's Heading

- Extending the exact same risk-gate contract beyond 2D Darcy flow to transient heat conduction and linear elasticity PDEs.
- Closed-loop active retraining workflows consuming queued `PENDING` OOD fallback samples automatically.
- Exploring Fourier Neural Operator (FNO) and resolution-invariant backbones alongside the Hard-BC U-Net ensemble.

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
