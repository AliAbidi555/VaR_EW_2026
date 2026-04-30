"""Backtesting framework for VaR models.

  - rolling_var: produce a forecast VaR series suitable for hit-testing.
  - kupiec_pof_test: unconditional coverage (LR test, chi-sq with 1 df).
  - christoffersen_cc_test: joint coverage + independence (chi-sq with 2 df).

Under both tests the null hypothesis is that the model's VaR is correctly
specified. A *low* p-value rejects the model.
"""
from __future__ import annotations

from typing import Callable, Literal

import numpy as np
import pandas as pd
from scipy import stats

from var_engine.var_models import (
    historical_var_es,
    parametric_ewma_var_es,
    parametric_var_es,
)


Method = Literal["historical", "parametric", "ewma"]

_METHOD_FNS: dict[Method, Callable] = {
    "historical": historical_var_es,
    "parametric": parametric_var_es,
    "ewma": parametric_ewma_var_es,
}


def rolling_var(
    returns: pd.Series,
    window: int = 250,
    method: Method = "historical",
    confidence_level: float = 0.99,
) -> pd.Series:
    """Compute a rolling 1-day VaR forecast.

    At each date t, the VaR forecast is computed using the prior ``window``
    observations (strictly t-window .. t-1) so the forecast is out-of-sample
    relative to the realised return at t.
    """
    if method not in _METHOD_FNS:
        raise ValueError(f"Unknown method {method!r}; choose from {list(_METHOD_FNS)}")
    fn = _METHOD_FNS[method]

    out = pd.Series(np.nan, index=returns.index, name=f"var_{method}")
    values = returns.values
    for i in range(window, len(returns)):
        train = values[i - window : i]
        out.iloc[i] = fn(train, confidence_level=confidence_level, horizon=1).var
    return out.dropna()


def kupiec_pof_test(
    returns: pd.Series | np.ndarray,
    var_series: pd.Series | np.ndarray,
    confidence_level: float = 0.99,
) -> dict:
    """Kupiec's Proportion-of-Failures test for unconditional coverage.

    H0: probability of a VaR breach equals (1 - confidence_level).
    Test statistic ~ chi-squared with 1 degree of freedom.
    """
    r, v = _align(returns, var_series)
    hits = (r < -v).astype(int)
    n = len(hits)
    x = int(hits.sum())
    p = 1.0 - confidence_level

    if x == 0:
        # Degenerate case: pi_hat = 0 makes log(pi_hat) undefined.
        # The likelihood-ratio reduces to -2 * n * log(1 - p).
        lr = -2.0 * n * np.log(1.0 - p)
    else:
        pi_hat = x / n
        log_unrestricted = (n - x) * np.log(1.0 - pi_hat) + x * np.log(pi_hat)
        log_restricted = (n - x) * np.log(1.0 - p) + x * np.log(p)
        lr = -2.0 * (log_restricted - log_unrestricted)

    p_value = float(1 - stats.chi2.cdf(lr, df=1))
    return {
        "test": "Kupiec POF",
        "n_observations": int(n),
        "n_exceedances": x,
        "expected_exceedances": float(n * p),
        "exceedance_rate": float(x / n),
        "lr_statistic": float(lr),
        "p_value": p_value,
        "reject_null_5pct": p_value < 0.05,
    }


def christoffersen_cc_test(
    returns: pd.Series | np.ndarray,
    var_series: pd.Series | np.ndarray,
    confidence_level: float = 0.99,
) -> dict:
    """Christoffersen's Conditional Coverage test.

    Combines Kupiec POF (correct frequency) with an independence test
    (no clustering of breaches). Joint statistic ~ chi-squared with 2 df.
    """
    r, v = _align(returns, var_series)
    hits = (r < -v).astype(int).values

    # Transition counts between consecutive days
    n00 = n01 = n10 = n11 = 0
    for prev, curr in zip(hits[:-1], hits[1:]):
        if prev == 0 and curr == 0:
            n00 += 1
        elif prev == 0 and curr == 1:
            n01 += 1
        elif prev == 1 and curr == 0:
            n10 += 1
        else:
            n11 += 1

    pi_01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi_11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi_hat = (n01 + n11) / (n00 + n01 + n10 + n11)

    def _safe_log(x: float) -> float:
        return float(np.log(x)) if x > 0 else 0.0

    log_unrestricted = (
        n00 * _safe_log(1 - pi_01)
        + n01 * _safe_log(pi_01)
        + n10 * _safe_log(1 - pi_11)
        + n11 * _safe_log(pi_11)
    )
    log_restricted = (
        (n00 + n10) * _safe_log(1 - pi_hat)
        + (n01 + n11) * _safe_log(pi_hat)
    )
    lr_ind = -2.0 * (log_restricted - log_unrestricted)
    p_ind = float(1 - stats.chi2.cdf(lr_ind, df=1))

    pof = kupiec_pof_test(r, v, confidence_level)
    lr_cc = pof["lr_statistic"] + lr_ind
    p_cc = float(1 - stats.chi2.cdf(lr_cc, df=2))

    return {
        "test": "Christoffersen CC",
        "lr_independence": float(lr_ind),
        "p_value_independence": p_ind,
        "lr_pof": pof["lr_statistic"],
        "p_value_pof": pof["p_value"],
        "lr_conditional_coverage": float(lr_cc),
        "p_value_conditional_coverage": p_cc,
        "reject_null_5pct": p_cc < 0.05,
        "transitions": {"n00": n00, "n01": n01, "n10": n10, "n11": n11},
    }


def _align(returns, var_series) -> tuple[pd.Series, pd.Series]:
    """Align returns and VaR forecasts on common index, drop NaNs."""
    r = pd.Series(returns).dropna()
    v = pd.Series(var_series).dropna()
    common = r.index.intersection(v.index) if hasattr(r, "index") else None
    if common is not None and len(common):
        return r.loc[common], v.loc[common]
    n = min(len(r), len(v))
    return r.iloc[-n:], v.iloc[-n:]
