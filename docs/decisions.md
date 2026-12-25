# Architectural & Engineering Decisions (`surroguard` v0.1)

## 1. Python Environment & NumPy ABI Pin
- **Decision:** Create `.venv` from Python 3.12.9 (`py -3.12 -m venv .venv --system-site-packages`) and pin `"numpy<2"` (`1.26.4`).
- **Context:** Global Python 3.14 lacks PyTorch CUDA wheels; Python 3.12 already has `torch 2.6.0+cu124`, `scipy 1.13.0`, and `scikit-learn 1.4.2` compiled against NumPy 1.x.
- **Trade-off:** Using `--system-site-packages` with `"numpy<2"` keeps CUDA 12.4 GPU acceleration intact without duplicating ~2.5 GB of PyTorch wheels, while preventing NumPy 2.x ABI breakage.

## 2. Physics Precision (`float64`) vs ML Inference (`float32`)
- **Decision:** Run sparse linear system assembly, `scipy.sparse.linalg.spsolve`, and discrete PDE residual calculation in `float64`; cast inputs to `float32` inside `DarcyDataset` and `OnnxRunner`.
- **Rationale:** Elliptic systems with high contrast ratios ($K_{\max}/K_{\min} \ge 100$) lose numerical conditioning in `float32`. Keeping exact solves and residual evaluations in `float64` guarantees exact-solver discrete residuals below $10^{-10}$ (observed $< 10^{-13}$).

## 3. Discretization: 5-Point Finite-Volume with Harmonic Face Averaging
- **Decision:** Node-centered/grid-aligned 5-point stencil on $[0, 1]^2$ with harmonic averaging of interface conductivities $K_{i+1/2,j} = \frac{2 K_{i,j} K_{i+1,j}}{K_{i,j} + K_{i+1,j}}$ and Dirichlet boundary rows ($A_{pp} = 1, b_p = g_p$).
- **Rationale:** Harmonic averaging preserves flux continuity across sharp discontinuous inclusions in the Far-OOD regime while maintaining 2nd-order spatial convergence $O(h^2)$ on smooth fields.

## 4. Surrogate UQ: 3-Member Deep Ensemble (`UNet2D`)
- **Decision:** Train 3 independent compact 2D U-Nets (`base_channels = 16`, ~485k parameters/member) with distinct weight initialization and data-shuffling seeds, embedding input/output normalization statistics as registered buffers inside each `UNet2D` module.
- **Rationale:** A single `EnsembleUNet` graph exports cleanly to ONNX (`opset 17`) and computes both `mean_field` and `std_field` in one forward pass, avoiding MC-Dropout stochasticity inside ONNX Runtime and providing sharper epistemic spread on OOD inputs.

## 5. Anti-Leakage Split Discipline
- **Decision:** Enforce four strictly disjoint non-test splits + two OOD test splits:
  - `train` (1200): model weights + input/output normalization stats only.
  - `val` (250): early stopping / checkpoint selection + fitting `LogLinearRiskProxy` (`StandardScaler` + `Ridge`).
  - `cal` (300): untouched until computing finite-sample split conformal scores $S_i = e_i / (\hat{\sigma}(x_i) + \epsilon_0)$.
  - `test_id` (300), `test_near_ood` (200), `test_far_ood` (200): final evaluation only.

## 6. Per-App Prometheus `CollectorRegistry`
- **Decision:** Instantiate a fresh `prometheus_client.CollectorRegistry` inside `create_app()` stored on `app.state` instead of using the global default registry at module import time.
- **Rationale:** Allows creating multiple isolated FastAPI `TestClient` instances in Pytest without duplicate timeseries registration errors.

## 7. Local Docker Status
- **Decision:** Author production-ready `Dockerfile`, `compose.yaml`, and `.github/workflows/ci.yml`, and verify Python/FastAPI/Streamlit/Pytest/Ruff locally.
- **Note:** Docker Desktop and WSL are not installed on this Windows host, so `docker compose up --build` is not executed locally and is documented honestly as unexecuted locally in `docs/progress.md` and `README.md`.

## 8. Monotone Risk Proxy & Hard Dirichlet BCs (v0.2.0)
- **Decision:** Replace raw `r_pde`/`r_bc`/`uq_mean` with Jacobi-preconditioned `r_jac` and scale-normalized `uq_rel`, constrain `LogLinearRiskProxy` to `Ridge(positive=True)`, and enforce Dirichlet BCs directly inside `UNet2D.forward`.
- **Rationale:** Unconstrained Ridge on unpreconditioned `r_pde` produced negative weights (`-0.0826`, `-0.1065`) in v0.1 because `r_pde` had near-zero correlation with ID error (`-0.0101`). Preconditioning by the matrix diagonal (`D^-1`) puts the residual in solution-space units (`r_jac` Spearman `0.9563` overall), and `positive=True` guarantees physical monotonicity under distribution shift.
