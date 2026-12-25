# Changelog

All notable changes to **SurroGuard** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-12-25

### Fixed
- **Monotone Conformal Risk Proxy (`LogLinearRiskProxy`):** Enforced non-negative Ridge weights (`positive=True`) so larger physics violations or higher uncertainty can never shrink predicted error bounds. Eliminated the v0.1 negative residual coefficients (`-0.0826`, `-0.1065`) that previously caused `38.5%` Far-OOD silent SLA violations at `eps_tol=0.10`.
- **Scale-Invariant Risk Signals:** Added Jacobi-preconditioned dimensionless residual `r_jac = ||D^-1(A u_hat - b)||_2 / (||u_hat||_2 + 1e-8)` and normalized ensemble uncertainty `uq_rel = ||std||_2 / (||u_hat||_2 + 1e-8)`. Overall Spearman correlation with true relative L2 error increased from `0.8189` (raw `r_pde`) to **`0.9563`** (`r_jac`: `0.7372` on ID, `0.9597` on Far-OOD).
- **PDEBench Discretization Alignment (`scripts/download_pdebench_darcy.py`):** Re-solved real PDEBench conductivity fields `K` with `DarcySparseSolver` so ground-truth labels match the node-centered 5-point harmonic stencil used by the verification gate and fallback solver (`max_res = 3.28e-13` on 5-sample sanity check, replacing the previous cell-centered mismatch).
- **Coverage Plot Legend Overlap:** Moved the legend cleanly above bars in `reports/figures/conformal_coverage_by_regime.png`.

### Added
- **Hard Dirichlet Boundary Enforcement (`UNet2D`):** Clamped boundary nodes in-graph (`bc_mask * bc_vals + (1 - bc_mask) * u_raw`), compatible with ONNX opset 17 and verified by integration test (`max_bc_err < 1e-5`).
- **`configs/darcy_v02.toml` & Retrained Ensemble (`darcy-unet-ens3-v0.2`):** Expanded splits (`2,400` train / `300` val / `400` cal), 70 epochs/member, and `lambda_rel_l2=1.0`, cutting ensemble `val` relative L2 error from `0.0377` to **`0.0193`** (median `0.0148`) and cutting ID `eps_tol=0.05` fallback rate from `93.3%` to **`15.0%`** at **`96.0%`** conformal coverage.
- **Multi-Resolution Scaling Benchmark (`reports/figures/resolution_scaling.png`):** Measured `SciPy spsolve` vs. `ONNX Runtime (CPU)` vs. `PyTorch (GPU)` at `64x64`, `128x128`, and `256x256` (`3.99x` CPU and **`16.21x`** GPU raw speedup at `256x256`; projected gated speedup **`4.72x`** GPU / **`2.49x`** CPU at 15% fallback).
- **Live Streamlit Cockpit Screenshot & Changelog:** Added `reports/figures/streamlit_cockpit.png` and `CHANGELOG.md`.
- **Dependabot Safety Rule:** Ignored major `numpy` 2.x bumps in `.github/dependabot.yml` to preserve Python 3.12 CUDA/SciPy ABI compatibility.

### Changed
- Replaced superseded `reports/benchmarks_v01.json` and `reports/benchmarks_v01.csv` with `reports/benchmarks_v02.json` and `reports/benchmarks_v02.csv`; updated `/api/v1/benchmarks` to prefer `v02` with `v01` fallback.
- Bumped package and FastAPI version to `0.2.0` and default config to `configs/darcy_v02.toml`.

## [0.1.0] - 2026-12-25

### Added
- Initial public release: protocol-decoupled `DarcyHeat2D` MMS-verified solver, deterministic ID/Near-OOD/Far-OOD generator, 3-seed U-Net ensemble with ONNX Runtime export, split conformal gate, FastAPI service with SQLite WAL audit/OOD queue and Prometheus `/metrics`, HTTP-isolated Streamlit cockpit, Docker Compose, GitHub Actions CI, and unit/integration test suite.
