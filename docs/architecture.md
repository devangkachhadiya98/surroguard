# SurroGuard System Architecture & Scaling Guide

## 1. End-to-End Inference & Routing Flow

```mermaid
flowchart LR
    Client["Client / Streamlit UI (HTTP)"] --> API["FastAPI Service (/api/v1/predict)"]
    API --> ONNX["OnnxRunner (3-Member U-Net Ensemble)"]
    ONNX -->|"mean_field, std_field (UQ)"| Res["PhysicsProblem.compute_residual (float64)"]
    Res -->|"r_jac, r_pde, uq_rel, contrast"| Gate["Monotone SplitConformalGate.evaluate (Zero-Label)"]
    Gate -->|"U_bound <= eps_tol"| Fast["FAST_PATH: Return Surrogate Field"]
    Gate -->|"U_bound > eps_tol"| Disp["FallbackDispatcher -> DarcySparseSolver (spsolve)"]
    Disp --> Exact["FALLBACK_PATH: Return Exact Field"]
    Fast --> Repo["InspectionRepository (SQLite audit log)"]
    Exact --> Repo
    Exact --> OOD["ood_queue (status=PENDING)"]
```

## 2. Plugin Protocol Spine (`src/surroguard/core/protocols.py`)

Every major subsystem sits behind a `@runtime_checkable` Python `Protocol`:

| Protocol | v0.1 Implementation | Phase 2/3 Plugin Target |
|---|---|---|
| `PhysicsProblem` | `DarcyHeat2DProblem` (harmonic 5-pt FVM) | 2D Helmholtz, Nonlinear Heat, Elasticity via `physics/registry.py` |
| `ReferenceSolver` | `DarcySparseSolver` (`scipy.sparse.linalg.spsolve`) | FEniCSx / PETSc / Firedrake solvers |
| `SurrogateRunner` | `OnnxRunner` (CPU) & `PyTorchRunner` | FNO, DeepONet, Triton Inference Server (`TritonRunner`) |
| `VerificationGate` | `SplitConformalGate` (`LogLinearRiskProxy` + split conformal) | Adaptive Conformal Inference (ACI) online quantile tracker |
| `FallbackDispatcher` | `InProcessDispatcher` (bounded `ThreadPoolExecutor`) | `CeleryRedisDispatcher` / Ray / Kubernetes Job queue |
| `InspectionRepository` | `SQLiteRepository` (`requests`, `ood_queue`, `models`) | `PostgresRepository` + S3/GCS artifact blob store |

Because `HybridRouter` (`src/surroguard/gate/router.py`) and the FastAPI routes (`src/surroguard/api/routes.py`) depend strictly on these protocols, swapping in a distributed Celery fallback worker or Postgres repository requires zero changes to routing or REST contract code.

## 3. Data & Anti-Leakage Separation

1. **`train` (1,200 ID):** Fits U-Net ensemble weights and input/output channel normalization buffers.
2. **`val` (250 ID):** Selects best per-member checkpoint and fits `LogLinearRiskProxy` (`StandardScaler` + `Ridge`).
3. **`cal` (300 ID):** Untouched until calibration; computes multiplicative nonconformity scores $S_i = e_i / (\hat{\sigma}(x_i) + \epsilon_0)$ and finite-sample quantile $\hat{q}_{1-\alpha}$.
4. **`test_id` (300), `test_near_ood` (200), `test_far_ood` (200):** Frozen held-out evaluation splits.

## 4. Phased Scaling Roadmap

- **Phase 1 (v0.1, Implemented):** Single-node FastAPI + ONNX Runtime CPU + SQLite WAL + `InProcessDispatcher` + Streamlit HTTP cockpit.
- **Phase 2:** Swap `InProcessDispatcher` -> `CeleryRedisDispatcher` for asynchronous high-DOF solver jobs (`GET /api/v1/jobs/{request_id}` already aliased), `SQLiteRepository` -> `PostgresRepository`, and `OnnxRunner` -> Triton/GPU batching.
- **Phase 3:** Closed-loop active retraining (`scripts/retrain_from_ood.py`) consuming `PENDING` records from `ood_queue`, online Adaptive Conformal Inference (ACI), and multi-PDE serving via `physics/registry.py`.
