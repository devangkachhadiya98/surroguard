# Prior Art & Technical Positioning

SurroGuard sits at the intersection of scientific ML surrogates, physics-informed verification, and distribution-free uncertainty quantification:

1. **Physics-Informed Neural Networks (PINNs) & Physics-Constrained Operators:**
   - PINNs incorporate PDE residuals into training loss to regularize solutions, yet still fail silently on unseen geometries or out-of-distribution coefficients at inference time.
   - SurroGuard uses a small differentiable residual penalty ($\lambda_{\text{pde}} = 10^{-3}$) during training, but treats the **exact discrete sparse residual** $r_{\text{pde}}(\hat{u}) = \|A(K)\hat{u} - b\|_2 / (\|b\|_2 + \delta)$ as an inference-time verification signal rather than assuming training converged everywhere.

2. **Neural Operators (FNO, DeepONet, U-Net PDE Surrogates):**
   - Neural operators provide fast forward approximations for parametric PDEs, but standard serving pipelines lack runtime error guarantees or automated solver fallback.
   - SurroGuard wraps the surrogate behind `SurrogateRunner`, so swapping a 2D U-Net for an FNO or DeepONet requires implementing a single protocol.

3. **Deep Ensembles & Uncertainty-Only Gating:**
   - Epistemic variance from deep ensembles correlates with OOD shift, yet uncalibrated UQ thresholds lack an explicit mapping to engineering error tolerances ($\varepsilon_{\text{tol}}$).
   - In our v0.2 `test_id` ablation at $\varepsilon_{\text{tol}} = 0.05$, `surroguard` achieves **`15.0%` fallback** (`0.67%` SLA violation) vs `17.3%` for `uq_only`. More strikingly, on `test_far_ood` at $\varepsilon_{\text{tol}} = 0.10$, `uq_only` silently fails **`99.00%`** of samples because hard-BC ensemble members agree on the wrong interior, while `surroguard` achieves **`0.00%`** SLA violation via the Jacobi-preconditioned residual `r_jac`.

4. **Split Conformal Prediction & Risk Control:**
   - Standard split conformal prediction provides distribution-free finite-sample coverage under exchangeability. SurroGuard calibrates a multiplicative nonconformity score $S_i = e_i / (\hat{\sigma}(x_i) + \epsilon_0)$ over a zero-label risk proxy combining discrete PDE/BC residuals, ensemble UQ, and conductivity contrast.
   - Crucially, our empirical evaluation across `test_id`, `test_near_ood`, and `test_far_ood` demonstrates both the strengths (valid `92.7%` ID coverage, `0.00%` Far-OOD SLA violations) and the expected breakdown of conformal coverage under severe non-exchangeable shift (motivating Adaptive Conformal Inference in future work).
