"""Data ingestion and portfolio construction.

Downloads adjusted close prices via yfinance, builds a multi-asset portfolio,
and computes log-returns at the asset and portfolio level.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import pandas as pd

# Credit-union-style treasury portfolio: ~90% Canadian fixed income, 10% equity.
# Mirrors the kind of investment book held by a Canadian credit union under
# BCFSA / OSFI capital and liquidity guidance — high-grade CAD fixed income
# dominates, with a small strategic equity holding. All TSX-listed, all CAD.
DEFAULT_PORTFOLIO: dict[str, float] = {
    "VAB.TO": 0.60,   # Vanguard Canadian Aggregate Bond Index ETF (broad fixed income)
    "XCB.TO": 0.20,   # iShares Canadian Corporate Bond Index ETF (credit spread)
    "XGB.TO": 0.10,   # iShares Canadian Government Bond Index ETF (duration)
    "XIU.TO": 0.10,   # iShares S&P/TSX 60 (Canadian large-cap equity)
}


def fetch_prices(
    tickers: Sequence[str],
    start: str | None = None,
    end: str | None = None,
    period: str = "5y",
) -> pd.DataFrame:
    """Download adjusted close prices.

    yfinance returns auto-adjusted close when ``auto_adjust=True``, which
    bakes in dividends and splits — appropriate for total-return analysis.
    """
    import yfinance as yf  # lazy import: keeps the math layer testable without yfinance

    tickers = list(tickers)
    kwargs = {"auto_adjust": True, "progress": False, "group_by": "column"}
    if start is not None or end is not None:
        df = yf.download(tickers, start=start, end=end, **kwargs)
    else:
        df = yf.download(tickers, period=period, **kwargs)

    if isinstance(df.columns, pd.MultiIndex):
        prices = df["Close"].copy()
    else:
        prices = df[["Close"]].copy()
        prices.columns = tickers

    prices = prices.dropna(how="all").ffill().dropna()
    return prices[tickers]


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log-returns: ln(P_t / P_{t-1})."""
    return np.log(prices / prices.shift(1)).dropna()


def portfolio_returns(
    asset_returns: pd.DataFrame,
    weights: Mapping[str, float],
) -> pd.Series:
    """Aggregate asset log-returns to a portfolio return series.

    Note: log-returns are not strictly additive across assets (they're additive
    across time). For small daily moves this is a standard approximation used
    throughout the FRM market-risk literature; for larger moves consider
    converting to simple returns first.
    """
    w = pd.Series(weights, dtype=float)
    common = [t for t in w.index if t in asset_returns.columns]
    w = w.loc[common] / w.loc[common].sum()
    return (asset_returns[common] * w).sum(axis=1)


def build_portfolio_returns(
    portfolio: Mapping[str, float] | None = None,
    period: str = "5y",
    start: str | None = None,
    end: str | None = None,
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """One-shot pipeline: fetch prices, compute returns, aggregate to portfolio.

    Returns ``(portfolio_returns, asset_returns, prices)``.
    """
    portfolio = portfolio or DEFAULT_PORTFOLIO
    prices = fetch_prices(list(portfolio.keys()), start=start, end=end, period=period)
    asset_returns = compute_log_returns(prices)
    port_ret = portfolio_returns(asset_returns, portfolio)
    port_ret.name = "portfolio"
    return port_ret, asset_returns, prices
