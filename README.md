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
