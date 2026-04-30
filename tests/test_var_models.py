"""Sanity tests against a known normal distribution.

Each VaR method should converge to the analytical normal VaR/ES given a
large enough sample drawn from N(mu, sigma^2).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from var_engine.backtest import (
    christoffersen_cc_test,
    kupiec_pof_test,
    rolling_var,
)
from var_engine.var_models import (
    historical_var_es,
    monte_carlo_var_es,
    parametric_ewma_var_es,
    parametric_var_es,
)


MU = 0.0005
SIGMA = 0.012
N = 50_000
ALPHA = 0.99


def _analytical_normal_var_es(mu: float, sigma: float, alpha: float):
    z = stats.norm.ppf(alpha)
    var = -(mu - z * sigma)
    es = -(mu - sigma * stats.norm.pdf(z) / (1 - alpha))
    return var, es


@pytest.fixture(scope="module")
def normal_returns():
    rng = np.random.default_rng(42)
    return pd.Series(rng.normal(MU, SIGMA, size=N))


def test_parametric_matches_analytical(normal_returns):
    var_a, es_a = _analytical_normal_var_es(MU, SIGMA, ALPHA)
    res = parametric_var_es(normal_returns, confidence_level=ALPHA)
    assert res.var == pytest.approx(var_a, rel=0.02)
    assert res.es == pytest.approx(es_a, rel=0.02)


def test_historical_converges_to_analytical(normal_returns):
    var_a, es_a = _analytical_normal_var_es(MU, SIGMA, ALPHA)
    res = historical_var_es(normal_returns, confidence_level=ALPHA)
    # Empirical quantile is noisier than the parametric estimate, so allow more slack.
    assert res.var == pytest.approx(var_a, rel=0.05)
    assert res.es == pytest.approx(es_a, rel=0.05)


def test_monte_carlo_single_asset_matches_analytical():
    """Single-asset MC with known mean/cov should match analytical normal VaR."""
    rng = np.random.default_rng(7)
    sample = pd.DataFrame({"A": rng.normal(MU, SIGMA, size=2000)})
    var_a, es_a = _analytical_normal_var_es(MU, SIGMA, ALPHA)
    res = monte_carlo_var_es(
        sample, weights={"A": 1.0}, confidence_level=ALPHA,
        n_simulations=50_000, seed=11,
    )
    assert res.var == pytest.approx(var_a, rel=0.05)
    assert res.es == pytest.approx(es_a, rel=0.05)


def test_horizon_scaling_is_sqrt_t(normal_returns):
    res1 = parametric_var_es(normal_returns, confidence_level=ALPHA, horizon=1)
    res10 = parametric_var_es(normal_returns, confidence_level=ALPHA, horizon=10)
    assert res10.var == pytest.approx(res1.var * np.sqrt(10), rel=1e-9)


def test_ewma_volatility_recursion_known_value():
    """For constant returns r, EWMA var should converge to r^2."""
    r = pd.Series([0.01] * 1000)
    from var_engine.var_models import ewma_volatility
    sigma = ewma_volatility(r, lam=0.94)
    assert sigma.iloc[-1] == pytest.approx(0.01, rel=1e-6)


def test_kupiec_accepts_correctly_specified_model(normal_returns):
    """Building VaR forecasts from the same DGP should yield ~1% breach rate."""
    var_series = pd.Series(
        np.full(len(normal_returns), -stats.norm.ppf(1 - ALPHA) * SIGMA - MU),
        index=normal_returns.index,
    )
    result = kupiec_pof_test(normal_returns, var_series, confidence_level=ALPHA)
    # With correct model and N=50k, the test should not reject at 5%.
    assert result["p_value"] > 0.05


def test_kupiec_rejects_misspecified_model(normal_returns):
    """A VaR set far too low should produce too many breaches and reject."""
    var_series = pd.Series(np.full(len(normal_returns), 0.001), index=normal_returns.index)
    result = kupiec_pof_test(normal_returns, var_series, confidence_level=ALPHA)
    assert result["reject_null_5pct"]


def test_christoffersen_runs(normal_returns):
    var_series = pd.Series(
        np.full(len(normal_returns), -stats.norm.ppf(1 - ALPHA) * SIGMA - MU),
        index=normal_returns.index,
    )
    result = christoffersen_cc_test(normal_returns, var_series, confidence_level=ALPHA)
    assert "p_value_conditional_coverage" in result
    assert 0 <= result["p_value_conditional_coverage"] <= 1


def test_rolling_var_shapes(normal_returns):
    series = rolling_var(normal_returns.iloc[:2000], window=250, method="historical")
    assert len(series) == 2000 - 250
