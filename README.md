# VaR & Expected Shortfall Engine

Three VaR methodologies (Historical Simulation, Variance-Covariance, Monte Carlo) plus Expected Shortfall and regulatory backtests, in production-grade Python. Includes a method-robustness sweep that backtests each model across portfolios spanning 0% → 100% equity exposure.

## Quick start

```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

Then run all cells. The notebook downloads ~5 years of daily price data via `yfinance`, builds an equity-tilted balanced portfolio (30% Canadian equity / 50% US equity (CAD-unhedged) / 20% Canadian fixed income), computes VaR/ES under each method, runs Kupiec POF + Christoffersen CC backtests, and finishes with a sweep comparing all three methods across six allocation profiles.

To regenerate the chart pack from the command line:

```bash
python scripts/generate_visualizations.py   # single-portfolio chart pack
python scripts/sweep_equity_mix.py          # method × allocation sweep
```

## Repo layout

```
var_engine/
├── data.py          # yfinance ingestion, portfolio construction, log-returns
├── var_models.py    # historical / parametric (incl. EWMA) / Monte Carlo VaR + ES
├── backtest.py      # rolling VaR series, Kupiec POF, Christoffersen CC
└── sweep.py         # equity-mix sweep across portfolios and methods
tests/
└── test_var_models.py   # validates each method against a known normal distribution
scripts/
├── generate_visualizations.py   # single-portfolio chart pack
└── sweep_equity_mix.py          # method × allocation comparison charts
visualizations/      # PNG outputs and sweep_results.csv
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

## Results — default portfolio

Pipeline run against the default equity-tilted balanced portfolio (30% XIU.TO / 50% VFV.TO / 20% VAB.TO) over **2021-04-30 → 2026-04-30** (1,255 trading days). The US equity sleeve uses VFV.TO (Vanguard's CAD-listed S&P 500 ETF, unhedged), so all returns are in CAD and USD/CAD FX is naturally embedded. Charts in [`visualizations/`](visualizations/), regenerable via `python scripts/generate_visualizations.py`.

### Per-asset, annualised

| Asset | Mean | Vol | Notes |
|---|---|---|---|
| XIU.TO (S&P/TSX 60) | 14.05% | 12.76% | Canadian large-cap; structurally calmer than the S&P 500 |
| VFV.TO (S&P 500 in CAD) | 14.13% | 14.93% | US large-cap; vol elevated by USD/CAD FX |
| VAB.TO (Canadian aggregate bond) | 0.58% | 6.55% | Bond vol nearly double the pre-2022 norm |

### Portfolio statistics

| Metric | Value |
|---|---|
| Annualised return | 11.39% |
| Annualised volatility | 10.76% |
| Sharpe (zero rf) | 1.06 |
| Skewness | −0.27 |
| Excess kurtosis | **6.47** (very fat tails) |
| Cumulative 5-year return | +71.27% |
| Worst day | −4.55% (2025-04-03, post-tariff-announcement) |
| Best day | +5.44% (2025-04-09, 90-day pause rally) |

### Correlations

| | XIU | VFV | VAB |
|---|---|---|---|
| **XIU** | 1.00 | 0.69 | 0.16 |
| **VFV** | 0.69 | 1.00 | 0.12 |
| **VAB** | 0.16 | 0.12 | 1.00 |

TSX 60 vs S&P 500 = **0.69** — strong but far from 1.0; sector composition and FX dynamics differ. Bonds vs equities = **+0.12 to +0.16** — positive, not the textbook negative. The diversification benefit pre-COVID 60/40 calibrations assumed has materially weakened in the post-2022 rate-shock regime.

### VaR / ES at the latest date (99%, 1-day)

| Method | VaR | ES |
|---|---|---|
| Historical Simulation | **1.77%** | **2.51%** |
| Parametric (Normal) | 1.53% | 1.76% |
| Parametric EWMA (λ=0.94) | 1.50% | 1.72% |
| Monte Carlo (20k sims) | 1.55% | 1.76% |

The 75 bps gap between historical and parametric ES is the **fat-tail signature** — under normality, the average loss in the tail is much smaller than what actually happened.

### Rolling backtest (1,004 out-of-sample days, 2022-05 → 2026-04)

| Method | Breaches | Expected | Rate | Kupiec p | Christoffersen CC p | Verdict |
|---|---|---|---|---|---|---|
| Historical | 18 | 10.0 | 1.79% | 0.023 | 0.009 | **Reject** |
| Parametric | 22 | 10.0 | 2.19% | 0.001 | 0.000 | **Reject (badly)** |
| Parametric EWMA | 17 | 10.0 | 1.69% | 0.045 | 0.013 | **Reject** |

All three methods reject at the 5% level on this equity-heavy portfolio. The independence test fails as well — breaches **cluster** in time (the April 2025 tariff cluster is the largest single contributor).

See [`07_rolling_var_backtest.png`](visualizations/07_rolling_var_backtest.png), [`08_ewma_volatility.png`](visualizations/08_ewma_volatility.png), and [`09_backtest_summary.png`](visualizations/09_backtest_summary.png).

## Results — method robustness across allocations

The sweep backtests all three methods (Historical, Parametric, Parametric EWMA) across six portfolios spanning 0% → 100% equity. The equity sleeve splits 40% Canadian (XIU.TO) / 60% US (VFV.TO); the remainder goes to VAB.TO. 18 backtests in total. Run with `python scripts/sweep_equity_mix.py` or via the notebook's section 10.

### Breach counts (expected = 10)

| Profile (Equity %) | Historical | Parametric | EWMA |
|---|---|---|---|
| Conservative (0%) | 10 | 11 | 14 |
| Income (20%) | 14 | 16 | 22 |
| Moderate (40%) | 13 | 18 | 21 |
| Balanced (60%) | 13 | 21 | 22 |
| Growth (80%) | 18 | 22 | 17 |
| Aggressive (100%) | 15 | 23 | 19 |

### Kupiec POF p-values (above 0.05 = passes at 5%)

| Profile | Historical | Parametric | EWMA |
|---|---|---|---|
| Conservative | **0.990** | **0.764** | 0.236 |
| Income | 0.236 | 0.082 | **0.001** |
| Moderate | 0.369 | **0.023** | **0.002** |
| Balanced | 0.369 | **0.002** | **0.001** |
| Growth | **0.023** | **0.001** | **0.045** |
| Aggressive | 0.143 | **0.000** | **0.011** |

(Bold = rejects null; model fails the test.) See [`10_sweep_breach_counts.png`](visualizations/10_sweep_breach_counts.png) and [`11_sweep_pvalue_heatmap.png`](visualizations/11_sweep_pvalue_heatmap.png).

## Key findings

1. **Method robustness ranking depends on the portfolio.** Historical Simulation degrades most gracefully as equity weight rises — it still passes Kupiec at 100% equity (p=0.143). Parametric (Normal) degrades fastest, with p < 0.001 once equity weight crosses 40%.

2. **EWMA is regime-fragile.** It under-reserves in calm bond regimes (Income, p=0.001) *and* in equity-heavy regimes (Growth, p=0.045). The same responsiveness that lets it adapt to vol regimes leaves it caught out by episodic shocks. The static methods are more stable across the allocation spectrum.

3. **Fat tails dominate equity-heavy portfolios.** Excess kurtosis on the default portfolio is 6.47 — substantially heavier than a normal distribution. The historical-vs-parametric ES gap (2.51% vs 1.76%) is the dollar cost of assuming normality on equity-heavy data. Phase-2 enhancements would replace the normal assumption with Student-t, EVT for the tail, or GARCH-family volatility.

4. **Bond-equity correlation has flipped positive.** Bonds vs Canadian equities = +0.16; bonds vs US equities = +0.12. In a rate-shock regime, both legs fall together. Diversification benefits in balanced portfolios calibrated on pre-COVID assumptions are smaller than the legacy 60/40 framework implies.

5. **TSX 60 is structurally calmer than the S&P 500.** XIU.TO at 12.76% annualised vol vs VFV.TO at 14.93% (the latter inflated by USD/CAD FX). Different sector composition: TSX is heavy in financials, energy, and materials; S&P 500 is tech-heavy and structurally more volatile.

6. **The dominant event in the data is now 2025, not 2022.** For the equity-tilted portfolio, the worst and best days are both inside the April 2025 tariff cycle (2025-04-03 down 4.55%, 2025-04-09 up 5.44%). The 2022 BoC hiking cycle, which dominated the bond-heavy portfolio, doesn't make the top moves once equity exposure is meaningful.
