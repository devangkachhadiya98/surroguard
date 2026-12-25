# SurroGuard Model Card (`darcy-unet-ens3-v0.2`)

## Model Overview
- **Model version:** `darcy-unet-ens3-v0.2`
- **Architecture:** 3-member Deep Ensemble (`EnsembleUNet`) of compact 2D U-Nets (`UNet2D`, `base_channels=16`, ~488k parameters per member, total ONNX FP32 size `5.696 MB`) with **in-graph hard Dirichlet boundary enforcement** (`bc_mask * bc_vals + (1 - bc_mask) * u_raw`).
- **Inputs:** 6-channel `(B, 6, N, N)` `float32` tensor `[log(K), f, bc_mask, bc_values * bc_mask, X, Y]`.
- **Outputs:** `(mean_field, std_field)` each of shape `(B, 1, N, N)` representing predicted PDE solution $\hat{u}$ and epistemic ensemble standard deviation $\sigma_{\hat{u}}$.
- **Runtime:** Exported to ONNX opset 17 (`surroguard_ensemble.onnx`) and served via ONNX Runtime `CPUExecutionProvider`.

## Intended Use
- Fast surrogate prediction for 2D steady-state heterogeneous diffusion / Darcy flow ($-\nabla \cdot (K \nabla u) = f$) on $[0, 1]^2$ with Dirichlet boundaries, strictly paired with the monotone `SplitConformalGate` and automatic fallback to `DarcySparseSolver`.
- **Not intended** for unsupervised high-consequence engineering deployment without the verification gate enabled.

## Training Data & Regimes
- Generated deterministically (`seed=20260101`, `configs/darcy_v02.toml`) with exact `float64` `scipy.sparse.linalg.spsolve` solutions (all exact residuals $\le 3.03 \times 10^{-11}$):
  - `train` (2,400) / `val` (300) / `cal` (400) / `test_id` (300): Smooth Gaussian Random Field conductivities with contrast ratio $K_{\max}/K_{\min} \in [2, 20]$.
  - `test_near_ood` (200): Higher contrast $[30.39, 99.48]$ and higher-frequency forcing/boundary modes.
  - `test_far_ood` (200): Discontinuous piecewise-constant geometric inclusions (circles, channels, barriers; contrast $[10.46, 276.72]$), localized Gaussian forcing, and sharp $\tanh$ boundary gradients.

## Measured Performance (`darcy-unet-ens3-v0.2`)
- **Validation (`val`, 300 ID samples):** `mean_rel_l2 = 0.0193`, `median_rel_l2 = 0.0148` (trained 70 epochs/member in `510.77 s` on RTX 3050 Ti 4 GB GPU).
- **ONNX FP32 Parity (32 `val` samples):** `mean_max_abs_diff = 3.58e-07`, `std_max_abs_diff = 3.69e-07`.
- **Held-Out Mean Surrogate Relative $L_2$ Error:**
  - `test_id` (300): `0.01922`
  - `test_near_ood` (200): `0.23971`
  - `test_far_ood` (200): `0.61240`
- **Gated SLA Compliance (`surroguard`, monotone `Ridge(positive=True)` at $\alpha=0.05$):**
  - `test_id` ($\varepsilon_{\text{tol}} = 0.05$): SLA violation drops from `4.33%` (`surrogate_only`) to **`0.67%`** with **`15.0%`** fallback; empirical conformal coverage **`96.0%`**.
  - `test_id` ($\varepsilon_{\text{tol}} = 0.10$): SLA violation **`0.33%`**, **`1.67%`** fallback, **`1.085x`** CPU speedup at $64 \times 64$.
  - `test_near_ood` & `test_far_ood` ($\varepsilon_{\text{tol}} \in \{0.02, 0.05, 0.10\}$): **`0.00%`** SLA violation (`100.0%` fallback). By contrast, `uq_only` fails **`99.00%`** of Far-OOD samples at $\varepsilon_{\text{tol}} = 0.10$.

## Limitations & Scientific Caveats
1. **Exchangeability Assumption:** Finite-sample split conformal guarantees ($1 - \alpha = 95\%$) hold theoretically under exchangeability (in-distribution). Under severe shift (`test_near_ood`, `test_far_ood`), empirical coverage of the raw bound drops to `76.0%` and `30.0%` respectively; safety is preserved because monotone positive weights on `r_jac`, `uq_rel`, and `contrast_ratio` push the bound well above $\varepsilon_{\text{tol}}$, triggering 100% solver fallback.
2. **Latency Scaling Across Resolutions:** At $64 \times 64$ (4,096 DOFs) on CPU, single-sample 3-model ensemble ONNX latency (`13.68 ms`) is near parity with `spsolve` (`14.05 ms`). Surrogate speedups grow substantially with grid resolution: **`2.15x` CPU / `4.72x` GPU** at $128 \times 128$ and **`3.99x` CPU / `16.21x` GPU** at $256 \times 256$.
3. **Training Resolution & Boundary Scope:** Trained at $64 \times 64$ with strictly positive conductivity $K > 0$ and Dirichlet boundary conditions; multi-resolution scaling timings evaluate the same convolutional architecture natively on $128 \times 128$ and $256 \times 256$ inputs without retraining at higher resolution.
