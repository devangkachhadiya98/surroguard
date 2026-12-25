"""Unit tests for split conformal quantile math, exchangeable coverage, and zero-label signature."""

from __future__ import annotations

import inspect

import numpy as np

from surroguard.core.protocols import VerificationGate
from surroguard.gate.conformal import SplitConformalGate, compute_conformal_quantile
from surroguard.gate.risk_proxy import LogLinearRiskProxy


def test_conformal_quantile_exact_order_statistic() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    # n=10, alpha=0.1 -> ceil(11 * 0.9) = ceil(9.9) = 10 -> max score 1.0
    assert compute_conformal_quantile(scores, alpha=0.1) == 1.0
    # n=10, alpha=0.05 -> ceil(11 * 0.95) = ceil(10.45) = 11 > 10 -> +inf
    assert np.isinf(compute_conformal_quantile(scores, alpha=0.05))
    # n=19, alpha=0.05 -> ceil(20 * 0.95) = 19 -> max
    scores19 = np.arange(1, 20, dtype=np.float64)
    assert compute_conformal_quantile(scores19, alpha=0.05) == 19.0


def test_exchangeable_empirical_coverage_matches_nominal() -> None:
    rng = np.random.default_rng(12345)
    alpha = 0.05
    n_cal = 300
    n_test = 1000
    coverages: list[float] = []

    for _ in range(25):
        val_x = rng.normal(size=(200, 4))
        val_sigma = np.exp(0.4 * val_x[:, 0] + 0.2 * val_x[:, 2] - 3.0)
        val_err = val_sigma * rng.lognormal(mean=0.0, sigma=0.3, size=200)

        cal_x = rng.normal(size=(n_cal, 4))
        cal_sigma = np.exp(0.4 * cal_x[:, 0] + 0.2 * cal_x[:, 2] - 3.0)
        cal_err = cal_sigma * rng.lognormal(mean=0.0, sigma=0.3, size=n_cal)

        gate = SplitConformalGate.fit_and_calibrate(
            val_features=val_x,
            val_errors=val_err,
            cal_features=cal_x,
            cal_errors=cal_err,
            eps_0=1e-6,
            default_alpha=alpha,
        )

        test_x = rng.normal(size=(n_test, 4))
        test_sigma_true = np.exp(0.4 * test_x[:, 0] + 0.2 * test_x[:, 2] - 3.0)
        test_err = test_sigma_true * rng.lognormal(mean=0.0, sigma=0.3, size=n_test)

        q = gate.get_quantile("surroguard", alpha=alpha)
        pred_sigma = gate.proxies["surroguard"].predict_sigma_batch(test_x)
        bounds = q * (pred_sigma + 1e-6)
        coverages.append(float(np.mean(test_err <= bounds)))

    mean_cov = float(np.mean(coverages))
    assert 0.93 <= mean_cov <= 0.97


def test_verification_gate_protocol_has_no_ground_truth_arg() -> None:
    sig = inspect.signature(VerificationGate.evaluate)
    param_names = set(sig.parameters.keys())
    forbidden = {"u_exact", "ground_truth", "target", "y_true", "exact_field"}
    assert param_names.isdisjoint(forbidden)

    sig_impl = inspect.signature(SplitConformalGate.evaluate)
    assert set(sig_impl.parameters.keys()).isdisjoint(forbidden)


def test_risk_proxy_serialization_roundtrip() -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 4))
    y = np.exp(0.5 * X[:, 0] - 2.0)
    proxy = LogLinearRiskProxy(feature_indices=(0, 1, 2, 3)).fit(X, y)
    restored = LogLinearRiskProxy.from_dict(proxy.to_dict())
    np.testing.assert_allclose(
        proxy.predict_sigma_batch(X), restored.predict_sigma_batch(X), rtol=1e-12
    )


def test_risk_proxy_enforces_non_negative_monotone_weights() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 4))
    # Intentionally inject negative correlation on features 0 and 1
    y = np.exp(-0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.4 * X[:, 2] - 2.0)
    proxy = LogLinearRiskProxy(feature_indices=(0, 1, 2, 3), ridge_alpha=1.0).fit(X, y)

    assert proxy.coef_ is not None
    assert np.all(proxy.coef_ >= 0.0)

    base = np.zeros(4, dtype=np.float64)
    higher = np.array([2.0, 2.0, 2.0, 2.0], dtype=np.float64)
    assert proxy.predict_sigma(higher) >= proxy.predict_sigma(base)
