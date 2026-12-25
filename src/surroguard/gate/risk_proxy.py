"""Zero-label regularized risk proxy estimator fitted strictly on validation predictions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from surroguard.core.types import PhysicsInput, ResidualReport, SurrogateResult

FEATURE_NAMES = (
    "log_r_jac",
    "log_r_pde",
    "log_uq_rel",
    "log_contrast_ratio",
)


def extract_risk_features(
    inputs: PhysicsInput,
    surrogate_result: SurrogateResult,
    residual_report: ResidualReport,
) -> np.ndarray:
    """Extract 4 dimensionless zero-label risk features.

    Returns [log(r_jac), log(r_pde), log(uq_rel), log(contrast_ratio)], where
    r_jac = ||D^-1(A u_hat - b)||_2 / (||u_hat||_2 + 1e-8) and
    uq_rel = ||std||_2 / (||u_hat||_2 + 1e-8).
    """
    r_jac = max(residual_report.preconditioned_residual, 0.0) + 1e-8
    r_pde = max(residual_report.pde_residual, 0.0) + 1e-8
    u_norm = float(np.linalg.norm(surrogate_result.mean_field))
    uq_rel = float(np.linalg.norm(surrogate_result.std_field)) / (u_norm + 1e-8) + 1e-8
    contrast = max(inputs.contrast_ratio, 1.0)
    return np.array(
        [
            np.log(r_jac),
            np.log(r_pde),
            np.log(uq_rel),
            np.log(contrast),
        ],
        dtype=np.float64,
    )


@dataclass
class LogLinearRiskProxy:
    """Regularized log-linear Ridge error-scale estimator predicting sigma(x) > 0."""

    feature_indices: tuple[int, ...] = (0, 1, 2, 3)
    ridge_alpha: float = 1.0
    eps_0: float = 1e-6
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    coef_: np.ndarray | None = None
    intercept_: float = 0.0

    def fit(self, X_features: np.ndarray, rel_l2_errors: np.ndarray) -> LogLinearRiskProxy:
        """Fit StandardScaler + Ridge on validation (OOF) features and true val errors."""
        from sklearn.linear_model import Ridge
        from sklearn.preprocessing import StandardScaler

        X_sub = np.asarray(X_features, dtype=np.float64)[:, list(self.feature_indices)]
        y_log = np.log(np.asarray(rel_l2_errors, dtype=np.float64) + self.eps_0)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sub)
        reg = Ridge(alpha=self.ridge_alpha, positive=True)
        reg.fit(X_scaled, y_log)

        self.mean_ = np.asarray(scaler.mean_, dtype=np.float64)
        self.scale_ = np.maximum(np.asarray(scaler.scale_, dtype=np.float64), 1e-8)
        self.coef_ = np.asarray(reg.coef_, dtype=np.float64)
        self.intercept_ = float(reg.intercept_)
        return self

    def predict_sigma_batch(self, X_features: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise RuntimeError("LogLinearRiskProxy has not been fitted.")
        X_sub = np.asarray(X_features, dtype=np.float64)[:, list(self.feature_indices)]
        X_scaled = (X_sub - self.mean_) / self.scale_
        log_pred = X_scaled @ self.coef_ + self.intercept_
        return np.exp(np.clip(log_pred, -15.0, 10.0))

    def predict_sigma(self, features: np.ndarray) -> float:
        arr = np.asarray(features, dtype=np.float64).reshape(1, -1)
        return float(self.predict_sigma_batch(arr)[0])

    def to_dict(self) -> dict[str, Any]:
        if self.mean_ is None or self.scale_ is None or self.coef_ is None:
            raise RuntimeError("Cannot serialize unfitted LogLinearRiskProxy.")
        return {
            "feature_indices": list(self.feature_indices),
            "ridge_alpha": self.ridge_alpha,
            "eps_0": self.eps_0,
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "coef": self.coef_.tolist(),
            "intercept": self.intercept_,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LogLinearRiskProxy:
        return cls(
            feature_indices=tuple(int(i) for i in data["feature_indices"]),
            ridge_alpha=float(data["ridge_alpha"]),
            eps_0=float(data["eps_0"]),
            mean_=np.asarray(data["mean"], dtype=np.float64),
            scale_=np.asarray(data["scale"], dtype=np.float64),
            coef_=np.asarray(data["coef"], dtype=np.float64),
            intercept_=float(data["intercept"]),
        )
