# VaR & Expected Shortfall Engine

Three VaR methodologies (Historical Simulation, Variance-Covariance, Monte Carlo) plus Expected Shortfall and regulatory backtests, in production-grade Python. The first of three FRM Part 1 portfolio projects.

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Then run all cells. The notebook downloads ~5 years of price data via `yfinance`, builds a credit-union-style treasury portfolio (~90% Canadian fixed income, 10% equity, all TSX-listed), computes VaR/ES under each method, and runs Kupiec POF + Christoffersen CC backtests with overlay charts.

## Repo layout

```
var_engine/
├── data.py          # yfinance ingestion, portfolio construction, log-returns
├── var_models.py    # historical / parametric (incl. EWMA) / Monte Carlo VaR + ES
└── backtest.py      # rolling VaR series, Kupiec POF, Christoffersen CC
tests/
└── test_var_models.py  # validates each method against a known normal distribution
notebook.ipynb       # primary interactive interface
```

## Methodology summary

| Method | Distributional assumption | Volatility model |
|---|---|---|
| Historical Simulation | None (empirical) | Implicit (rolling window) |
| Variance-Covariance | Normal | Sample std, or EWMA (λ=0.94) |
| Monte Carlo | Multivariate normal | Sample covariance, Cholesky |

All VaR functions accept `confidence_level` (default 0.99) and `horizon` (default 1, scaled by √t). VaR is reported as a **positive loss number** throughout.

## Backtests

- **Kupiec POF** — unconditional coverage: are exceedances at the expected rate?
- **Christoffersen CC** — joint test of coverage *and* independence (no clustering).

Both report LR statistics and p-values; the rolling backtest in the notebook plots actual P&L vs. forecast VaR with exceedance markers.

## Results

Pipeline run against the default credit-union treasury portfolio (60% VAB.TO / 20% XCB.TO / 10% XGB.TO / 10% XIU.TO) over **2021-04-30 → 2026-04-30** (1,255 trading days). Charts in [`visualizations/`](visualizations/), regenerable via `python scripts/generate_visualizations.py`.

### Per-asset, annualised

| Asset | Mean | Vol | Notes |
|---|---|---|---|
| VAB.TO (aggregate bond) | 0.60% | 6.55% | Vol nearly double the pre-2022 norm |
| XCB.TO (corporate bond) | 2.21% | 5.64% | Best risk-adjusted bond return — credit spread + shorter duration |
| XGB.TO (government bond) | 0.09% | 6.89% | Five years of GoC bonds for ~zero return |
| XIU.TO (S&P/TSX 60) | 14.05% | 12.76% | TSX 60 calmer than the S&P 500 (~18-20% over the same period) |

Worst portfolio day **−1.33% (2022-06-13)**, best day **+2.16% (2022-11-10)** — both inside the BoC hiking cycle. See [`visualizations/02_asset_return_vs_vol.png`](visualizations/02_asset_return_vs_vol.png) and [`04_portfolio_returns.png`](visualizations/04_portfolio_returns.png).

### Correlations — the textbook hedge has weakened

| | VAB | XCB | XGB | XIU |
|---|---|---|---|---|
| **VAB** | 1.00 | 0.90 | 0.97 | 0.16 |
| **XCB** | 0.90 | 1.00 | 0.89 | 0.21 |
| **XGB** | 0.97 | 0.89 | 1.00 | 0.15 |
| **XIU** | 0.16 | 0.21 | 0.15 | 1.00 |

Bonds and Canadian equities are **positively correlated (+0.15 to +0.21)**, not the textbook negative. In a rate-shock regime both legs fall together. See [`03_correlation_heatmap.png`](visualizations/03_correlation_heatmap.png).

### VaR / ES at the latest date (99%, 1-day)

| Method | VaR | ES |
|---|---|---|
| Historical Simulation | 0.91% | 1.07% |
| Parametric (Normal) | 0.87% | 1.00% |
| Parametric EWMA (λ=0.94) | 0.78% | 0.90% |
| Monte Carlo (20k sims) | 0.86% | 1.00% |

EWMA reads the lowest because recent volatility has receded since 2022. See [`05_var_es_comparison.png`](visualizations/05_var_es_comparison.png) and [`06_return_distribution_with_var.png`](visualizations/06_return_distribution_with_var.png).

### Rolling backtest (1,004 out-of-sample days, 2022-05 → 2026-04)

| Method | Breaches | Expected | Rate | Kupiec p | Christoffersen CC p | Verdict |
|---|---|---|---|---|---|---|
| Historical | 11 | 10.0 | 1.10% | 0.764 | 0.846 | **Pass** |
| Parametric | 12 | 10.0 | 1.20% | 0.546 | 0.721 | **Pass** |
| Parametric EWMA | 17 | 10.0 | 1.69% | **0.045** | 0.076 | Rejects Kupiec at 5% |

See [`07_rolling_var_backtest.png`](visualizations/07_rolling_var_backtest.png), [`08_ewma_volatility.png`](visualizations/08_ewma_volatility.png), and [`09_backtest_summary.png`](visualizations/09_backtest_summary.png).

### Key findings about the Canadian markets

1. **The post-COVID bond shock dominates the data.** Canadian aggregate bond vol came in at 6.5% annualised — roughly double the pre-2022 norm. Both the worst and best portfolio days sit inside the 2022 BoC hiking cycle (March 2022 – April 2023, 0.25% → 4.50%).

2. **Bond-equity correlation flipped positive.** With correlation +0.15 to +0.21 in this sample (vs. the textbook −0.2 to −0.3), the diversification benefit credit unions traditionally rely on is materially smaller than legacy 60/40 calibrations assume.

3. **Corporate bonds beat governments — with less volatility.** XCB returned 2.21% / 5.64% vol vs. XGB's 0.09% / 6.89% vol. Shorter average duration and the credit spread cushion explain the gap.

4. **TSX 60 is structurally calmer than the S&P 500.** 12.8% annualised vol vs. ~18-20% on US large-caps over the same window — a function of TSX's heavy tilt toward financials, energy, and materials.

5. **EWMA fails Kupiec backtesting.** EWMA cuts σ aggressively as recent vol drops, so when episodic shocks land it under-forecasts risk: 17 breaches against 10 expected, p = 0.045. The static parametric and historical methods are better calibrated to the post-2022 regime. The independence test is fine in all three models — breaches scatter, they don't cluster.
