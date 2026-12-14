# SurroGuard Model Card (`darcy-unet-ens3-v0.1`)

## Model Overview
- **Model version:** `darcy-unet-ens3-v0.1`
- **Architecture:** 3-member Deep Ensemble (`EnsembleUNet`) of compact 2D U-Nets (`UNet2D`, `base_channels=16`, ~487k parameters per member, total ONNX FP32 size `5.694 MB`).
- **Inputs:** 6-channel `(B, 6, 64, 64)` `float32` tensor `[log(K), f, bc_mask, bc_values * bc_mask, X, Y]`.
- **Outputs:** `(mean_field, std_field)` each of shape `(B, 1, 64, 64)` representing predicted PDE solution $\hat{u}$ and epistemic ensemble standard deviation $\sigma_{\hat{u}}$.
- **Runtime:** Exported to ONNX opset 17 (`surroguard_ensemble.onnx`) and served via ONNX Runtime `CPUExecutionProvider`.

## Intended Use
- Fast surrogate prediction for 2D steady-state heterogeneous diffusion / Darcy flow ($-\nabla \cdot (K \nabla u) = f$) on $[0, 1]^2$ with Dirichlet boundaries, strictly paired with `SplitConformalGate` and automatic fallback to `DarcySparseSolver`.
- **Not intended** for unsupervised high-consequence engineering deployment without the verification gate enabled.

## Training Data & Regimes
- Generated deterministically (`seed=20260101`, `configs/darcy_v01.toml`) with exact `float64` `scipy.sparse.linalg.spsolve` solutions (all exact residuals $\le 3.03 \times 10^{-11}$):
  - `train` (1,200) / `val` (250) / `cal` (300) / `test_id` (300): Smooth Gaussian Random Field conductivities with contrast ratio $K_{\max}/K_{\min} \in [2, 20]$.
  - `test_near_ood` (200): Higher contrast $[30.39, 99.48]$ and higher-frequency forcing/boundary modes.
  - `test_far_ood` (200): Discontinuous piecewise-constant geometric inclusions (circles, channels, barriers; contrast $[10.46, 276.72]$), localized Gaussian forcing, and sharp $\tanh$ boundary gradients.

## Measured Performance (`darcy-unet-ens3-v0.1`)
- **Validation (`val`, 250 ID samples):** `mean_rel_l2 = 0.0377`, `median_rel_l2 = 0.0312` (trained 60 epochs/member in `215.62 s` on RTX 3050 Ti 4 GB GPU).
- **ONNX FP32 Parity (32 `val` samples):** `mean_max_abs_diff = 3.58e-07`, `std_max_abs_diff = 3.42e-07`.
- **Held-Out Mean Surrogate Relative $L_2$ Error:**
  - `test_id` (300): `0.0384`
  - `test_near_ood` (200): `0.2824`
  - `test_far_ood` (200): `0.6700`
- **Gated SLA Compliance (`surroguard` at $\alpha=0.05$):**
  - `test_id` ($\varepsilon_{\text{tol}} = 0.05$): SLA violation drops from `18.00%` (`surrogate_only`) to **`0.33%`**; empirical conformal coverage **`92.67%`**.
  - `test_id` ($\varepsilon_{\text{tol}} = 0.10$): SLA violation **`3.00%`** with only **`8.33%`** fallback rate.
  - `test_far_ood` ($\varepsilon_{\text{tol}} = 0.05$): **`0.00%`** SLA violation (`100.0%` fallback), whereas `residual_only` suffers `43.50%` SLA violation.

## Limitations & Scientific Caveats
1. **Exchangeability Assumption:** Finite-sample split conformal guarantees ($1 - \alpha = 95\%$) hold under exchangeability (in-distribution). Under severe distribution shift (`test_near_ood`, `test_far_ood`), empirical coverage of the raw bound drops to `5.5%` and `0.0%` respectively; safety is preserved because elevated UQ/contrast/residual features push the bound above $\varepsilon_{\text{tol}}$, triggering solver fallback.
2. **Latency Scaling at $64 \times 64$ on CPU:** On CPU at $64 \times 64$ (4,096 DOFs), single-sample 3-model ensemble ONNX latency (`11.72 ms` mean) is near parity with direct SuperLU `spsolve` (`10.94 ms` mean), so gated paths with high fallback rates are slower (`~0.51x–0.97x`) than `solver_only` on CPU at $64 \times 64$. Surrogate speedups materialize at higher grid resolutions ($128 \times 128$, where `spsolve` measured `90.34 ms`), batched inference (`8.04 ms/item` at `b=16`), nonlinear PDEs, or GPU serving.
3. **Boundary & Grid Scope:** Fixed to $64 \times 64$ square grids with strictly positive conductivity $K > 0$ and Dirichlet boundary conditions in v0.1.
