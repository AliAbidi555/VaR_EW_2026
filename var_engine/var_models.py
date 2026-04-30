"""VaR and Expected Shortfall models.

Three methodologies:
  1. Historical Simulation       — empirical, distribution-free
  2. Variance-Covariance         — normal assumption (sample std or EWMA)
  3. Monte Carlo                 — multivariate normal via Cholesky

All functions return positive loss numbers (i.e. a 99% 1-day VaR of 0.025
means a 2.5% loss). Multi-day scaling uses the standard sqrt-of-time rule.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class VaRResult:
    method: str
    var: float
    es: float
    confidence_level: float = 0.99
    horizon: int = 1
    extras: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "Method": self.method,
            "Confidence": f"{self.confidence_level:.0%}",
            "Horizon (days)": self.horizon,
            "VaR": self.var,
            "ES": self.es,
        }


def _sqrt_t(value: float, horizon: int) -> float:
    return float(value) * np.sqrt(horizon)


# ---------------------------------------------------------------------------
# 1. Historical Simulation
# ---------------------------------------------------------------------------

def historical_var_es(
    returns: pd.Series | np.ndarray,
    confidence_level: float = 0.99,
    horizon: int = 1,
) -> VaRResult:
    """Empirical VaR = -percentile; ES = -mean(tail)."""
    r = np.asarray(returns, dtype=float)
    alpha = 1.0 - confidence_level
    threshold = np.quantile(r, alpha)
    var = -threshold
    tail = r[r <= threshold]
    es = -tail.mean() if tail.size else var
    return VaRResult(
        method="Historical Simulation",
        var=_sqrt_t(var, horizon),
        es=_sqrt_t(es, horizon),
        confidence_level=confidence_level,
        horizon=horizon,
        extras={"n_observations": len(r), "n_tail": int(tail.size)},
    )


# ---------------------------------------------------------------------------
# 2. Variance-Covariance (parametric, normal)
# ---------------------------------------------------------------------------

def parametric_var_es(
    returns: pd.Series | np.ndarray,
    confidence_level: float = 0.99,
    horizon: int = 1,
) -> VaRResult:
    """Normal-distribution VaR/ES using sample mean and std.

    VaR = -(mu - z * sigma)
    ES  = -(mu - sigma * phi(z) / (1 - alpha))
    """
    r = np.asarray(returns, dtype=float)
    mu = r.mean()
    sigma = r.std(ddof=1)
    z = stats.norm.ppf(confidence_level)
    var = -(mu - z * sigma)
    es = -(mu - sigma * stats.norm.pdf(z) / (1 - confidence_level))
    return VaRResult(
        method="Parametric (Normal)",
        var=_sqrt_t(var, horizon),
        es=_sqrt_t(es, horizon),
        confidence_level=confidence_level,
        horizon=horizon,
        extras={"mu": float(mu), "sigma": float(sigma)},
    )


# ---------------------------------------------------------------------------
# EWMA volatility (RiskMetrics convention, lambda = 0.94)
# ---------------------------------------------------------------------------

def ewma_volatility(
    returns: pd.Series | np.ndarray,
    lam: float = 0.94,
) -> pd.Series:
    """RiskMetrics EWMA volatility: sigma_t^2 = lam * sigma_{t-1}^2 + (1-lam) * r_{t-1}^2.

    Zero-mean assumption (standard RiskMetrics simplification). Seeded with
    the first squared return.
    """
    r = pd.Series(returns).dropna().astype(float)
    var = np.empty(len(r))
    var[0] = float(r.iloc[0]) ** 2
    r_vals = r.values
    for i in range(1, len(r)):
        var[i] = lam * var[i - 1] + (1.0 - lam) * r_vals[i - 1] ** 2
    return pd.Series(np.sqrt(var), index=r.index, name=f"ewma_sigma_lam={lam}")


def parametric_ewma_var_es(
    returns: pd.Series | np.ndarray,
    confidence_level: float = 0.99,
    horizon: int = 1,
    lam: float = 0.94,
) -> VaRResult:
    """Parametric VaR/ES using EWMA volatility (uses the latest sigma)."""
    sigma = float(ewma_volatility(returns, lam=lam).iloc[-1])
    z = stats.norm.ppf(confidence_level)
    var = z * sigma  # zero-mean assumption matches the EWMA convention
    es = sigma * stats.norm.pdf(z) / (1 - confidence_level)
    return VaRResult(
        method=f"Parametric EWMA (lam={lam})",
        var=_sqrt_t(var, horizon),
        es=_sqrt_t(es, horizon),
        confidence_level=confidence_level,
        horizon=horizon,
        extras={"sigma_latest": sigma, "lambda": lam},
    )


# ---------------------------------------------------------------------------
# 3. Monte Carlo (multivariate normal via Cholesky)
# ---------------------------------------------------------------------------

def monte_carlo_var_es(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float] | Sequence[float],
    confidence_level: float = 0.99,
    horizon: int = 1,
    n_simulations: int = 10_000,
    seed: int | None = None,
) -> VaRResult:
    """Monte Carlo VaR/ES via Cholesky-decomposed multivariate normal.

    For a 1-day horizon, samples one multivariate normal draw per simulation
    using the empirical mean and covariance of asset returns. For multi-day
    horizons, scales the 1-day VaR/ES by sqrt(t) (standard square-root-of-time).
    """
    if isinstance(weights, Mapping):
        cols = [c for c in weights.keys() if c in asset_returns.columns]
        w = np.array([weights[c] for c in cols], dtype=float)
        returns = asset_returns[cols]
    else:
        returns = asset_returns
        w = np.asarray(weights, dtype=float)
    w = w / w.sum()

    rng = np.random.default_rng(seed)
    mu = returns.mean().values
    cov = returns.cov().values
    L = np.linalg.cholesky(cov)

    z = rng.standard_normal((n_simulations, len(w)))
    sims = mu + z @ L.T
    port_sims = sims @ w

    alpha = 1.0 - confidence_level
    threshold = np.quantile(port_sims, alpha)
    var = -threshold
    tail = port_sims[port_sims <= threshold]
    es = -tail.mean() if tail.size else var

    return VaRResult(
        method="Monte Carlo",
        var=_sqrt_t(var, horizon),
        es=_sqrt_t(es, horizon),
        confidence_level=confidence_level,
        horizon=horizon,
        extras={
            "n_simulations": n_simulations,
            "n_assets": len(w),
            "simulated_returns": port_sims,
        },
    )
