"""Split conformal risk control verification gate."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from surroguard.core.types import (
    GateDecision,
    PhysicsInput,
    ResidualReport,
    RouteDecision,
    SurrogateResult,
)
from surroguard.gate.risk_proxy import LogLinearRiskProxy, extract_risk_features

POLICY_FEATURE_MAP: dict[str, tuple[int, ...]] = {
    "surroguard": (0, 1, 2, 3),
    "residual_only": (0,),
    "uq_only": (2,),
}


def compute_conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Compute finite-sample split conformal quantile at miscoverage level alpha.

    Returns the k-th smallest value for k = ceil((n + 1) * (1 - alpha)),
    or +inf if k > n.
    """
    arr = np.asarray(scores, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Calibration scores array must not be empty.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    k = math.ceil((n + 1) * (1.0 - alpha))
    if k > n:
        return float("inf")
    k = max(1, k)
    return float(np.sort(arr)[k - 1])


class SplitConformalGate:
    """Zero-label VerificationGate using calibrated risk proxies and split conformal bounds."""

    def __init__(
        self,
        proxies: dict[str, LogLinearRiskProxy],
        scores: dict[str, np.ndarray],
        eps_0: float = 1e-6,
        default_alpha: float = 0.05,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.proxies = proxies
        self.scores = {k: np.sort(np.asarray(v, dtype=np.float64)) for k, v in scores.items()}
        self.eps_0 = float(eps_0)
        self.default_alpha = float(default_alpha)
        self.metadata = metadata or {}

    @classmethod
    def fit_and_calibrate(
        cls,
        val_features: np.ndarray,
        val_errors: np.ndarray,
        cal_features: np.ndarray,
        cal_errors: np.ndarray,
        ridge_alpha: float = 1.0,
        eps_0: float = 1e-6,
        default_alpha: float = 0.05,
        metadata: dict[str, Any] | None = None,
    ) -> SplitConformalGate:
        """Fit risk proxies strictly on val split and calibrate quantiles strictly on cal split."""
        proxies: dict[str, LogLinearRiskProxy] = {}
        scores: dict[str, np.ndarray] = {}
        cal_err = np.asarray(cal_errors, dtype=np.float64)

        for policy, feat_idx in POLICY_FEATURE_MAP.items():
            proxy = LogLinearRiskProxy(
                feature_indices=feat_idx,
                ridge_alpha=ridge_alpha,
                eps_0=eps_0,
            ).fit(val_features, val_errors)
            sigmas_cal = proxy.predict_sigma_batch(cal_features)
            nonconf = cal_err / (sigmas_cal + eps_0)
            proxies[policy] = proxy
            scores[policy] = np.sort(nonconf)

        meta = dict(metadata or {})
        meta["n_val"] = int(len(val_errors))
        meta["n_cal"] = int(len(cal_errors))
        meta["default_quantiles"] = {
            pol: compute_conformal_quantile(sc, default_alpha) for pol, sc in scores.items()
        }
        return cls(
            proxies=proxies,
            scores=scores,
            eps_0=eps_0,
            default_alpha=default_alpha,
            metadata=meta,
        )

    def get_quantile(self, policy: str = "surroguard", alpha: float | None = None) -> float:
        a = self.default_alpha if alpha is None else float(alpha)
        if policy not in self.scores:
            raise KeyError(f"Policy '{policy}' not calibrated. Available: {list(self.scores)}")
        return compute_conformal_quantile(self.scores[policy], a)

    def evaluate(
        self,
        inputs: PhysicsInput,
        surrogate_result: SurrogateResult,
        residual_report: ResidualReport,
        tolerance_eps: float,
        alpha: float = 0.05,
        policy: str = "surroguard",
    ) -> GateDecision:
        """Evaluate risk bound strictly without ground truth and decide route."""
        if policy not in self.proxies:
            raise KeyError(f"Unsupported calibrated policy '{policy}'.")
        feats = extract_risk_features(inputs, surrogate_result, residual_report)
        sigma = self.proxies[policy].predict_sigma(feats)
        q = self.get_quantile(policy=policy, alpha=alpha)
        bound = float(q * (sigma + self.eps_0))

        if bound <= tolerance_eps:
            route = RouteDecision.FAST_PATH
            reason = f"Conformal bound {bound:.4f} <= tolerance {tolerance_eps:.4f}"
        else:
            route = RouteDecision.FALLBACK_PATH
            reason = f"Conformal bound {bound:.4f} > tolerance {tolerance_eps:.4f}"

        return GateDecision(
            route=route,
            conformal_bound=bound,
            risk_proxy_sigma=sigma,
            quantile=q,
            alpha=float(alpha),
            tolerance_eps=float(tolerance_eps),
            policy=policy,
            reason=reason,
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "eps_0": self.eps_0,
            "default_alpha": self.default_alpha,
            "metadata": self.metadata,
            "proxies": {k: v.to_dict() for k, v in self.proxies.items()},
            "scores": {k: v.tolist() for k, v in self.scores.items()},
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> SplitConformalGate:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        proxies = {k: LogLinearRiskProxy.from_dict(v) for k, v in raw["proxies"].items()}
        scores = {k: np.asarray(v, dtype=np.float64) for k, v in raw["scores"].items()}
        return cls(
            proxies=proxies,
            scores=scores,
            eps_0=float(raw["eps_0"]),
            default_alpha=float(raw["default_alpha"]),
            metadata=raw.get("metadata", {}),
        )
