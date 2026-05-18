"""Closed-form affine calibration variants — the entire PGBC method in ~80 LOC.

All four functions share the signature `(mu, y, s_pop) -> (alpha, beta)` so the
caller can swap them without changing surrounding code. Empty support (`K=0`)
always returns the identity (alpha=1, beta=0), which reduces to the
foundation-model output via `y_pred = alpha * mu_test + beta`.

  pgbc_fit          Bayesian prior + heteroscedastic weighting (paper method)
  wls_fit           no prior, same heteroscedastic weighting
  pgbc_uniform_fit  prior + uniform weighting (s_pop ignored)
  bias_only_fit     alpha fixed at 1; only the offset is estimated
"""

from __future__ import annotations
from typing import Sequence, Tuple

import numpy as np


def _arr(x):
    return np.asarray(x, dtype=float).reshape(-1)


def _hetero(s_pop: np.ndarray, sigma_base: float) -> np.ndarray:
    s_pop = np.where(np.isnan(s_pop), 0.0, s_pop)
    return 1.0 / (sigma_base ** 2 + s_pop ** 2)


def pgbc_fit(mu, y, s_pop, sigma_0_alpha=0.5, sigma_0_beta=1.0, sigma_base=0.5) -> Tuple[float, float]:
    """Population-Guided Bayesian Calibration."""
    mu, y, s_pop = _arr(mu), _arr(y), _arr(s_pop)
    if mu.size == 0:
        return 1.0, 0.0
    X = np.column_stack([mu, np.ones_like(mu)])
    w = _hetero(s_pop, sigma_base)
    Xt_W = X.T * w
    V0_inv = np.diag([1.0 / sigma_0_alpha ** 2, 1.0 / sigma_0_beta ** 2])
    theta = np.linalg.solve(V0_inv + Xt_W @ X,
                            V0_inv @ np.array([1.0, 0.0]) + Xt_W @ y)
    return float(theta[0]), float(theta[1])


def pgbc_uniform_fit(mu, y, s_pop, sigma_0_alpha=0.5, sigma_0_beta=1.0, sigma_base=0.5) -> Tuple[float, float]:
    """PGBC with uniform weights — same prior, s_pop ignored."""
    mu, y, _ = _arr(mu), _arr(y), _arr(s_pop)
    if mu.size == 0:
        return 1.0, 0.0
    X = np.column_stack([mu, np.ones_like(mu)])
    w = np.full_like(mu, 1.0 / sigma_base ** 2)
    Xt_W = X.T * w
    V0_inv = np.diag([1.0 / sigma_0_alpha ** 2, 1.0 / sigma_0_beta ** 2])
    theta = np.linalg.solve(V0_inv + Xt_W @ X,
                            V0_inv @ np.array([1.0, 0.0]) + Xt_W @ y)
    return float(theta[0]), float(theta[1])


def wls_fit(mu, y, s_pop, sigma_base=0.5) -> Tuple[float, float]:
    """Weighted least squares — heteroscedastic but no Bayesian prior."""
    mu, y, s_pop = _arr(mu), _arr(y), _arr(s_pop)
    if mu.size == 0:
        return 1.0, 0.0
    if mu.size == 1:
        return 1.0, float(y[0] - mu[0])
    X = np.column_stack([mu, np.ones_like(mu)])
    w = _hetero(s_pop, sigma_base)
    Xt_W = X.T * w
    A = Xt_W @ X + 1e-8 * np.eye(2)
    theta = np.linalg.solve(A, Xt_W @ y)
    return float(theta[0]), float(theta[1])


def bias_only_fit(mu, y, s_pop, sigma_0_beta=1.0, sigma_base=0.5) -> Tuple[float, float]:
    """alpha=1 fixed; estimate only the bias beta with the prior + W."""
    mu, y, s_pop = _arr(mu), _arr(y), _arr(s_pop)
    if mu.size == 0:
        return 1.0, 0.0
    w = _hetero(s_pop, sigma_base)
    beta = (w * (y - mu)).sum() / (1.0 / sigma_0_beta ** 2 + w.sum())
    return 1.0, float(beta)


def predict(alpha: float, beta: float, mu: float,
            label_min: float = -np.inf, label_max: float = np.inf) -> float:
    """Apply the affine fit and clip to the dataset's valid label range."""
    return float(np.clip(alpha * mu + beta, label_min, label_max))
