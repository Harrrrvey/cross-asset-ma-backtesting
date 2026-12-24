# Cross-Asset Moving Average Backtests

Does tuning a moving-average crossover improve performance on unseen data? This study tests 90 window pairs on the S&P 500 and compares a fixed 50/200 rule, logistic regression and buy-and-hold across five markets.

**The original study found a small average gain from tuning, concentrated in two of five test folds.** The tuned rule averaged 0.91 versus 0.86 for the fixed rule. In the last fold, it trailed by 0.39.

![Original S&P 500 walk-forward scores. Tuning won folds 1 and 4 and lost folds 2, 3 and 5.](docs/walk-forward.svg)

The chart preserves the original CAGR-to-volatility scores. The current implementation reports arithmetic Sharpe ratios and corrects the training cutoff and rolling-window initialization. See the [research notes](docs/study.md) for historical results, methodology and limitations.

## Quick start

Use Python 3.11–3.13. From the repository root on macOS or Linux, run the complete analysis on seeded synthetic prices.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m ma_study --demo
```

Open `results/demo/overview.png` to inspect growth curves, cross-asset performance, the parameter grid and walk-forward results. The demo tests the workflow and carries no market evidence.

## Market data

To request daily adjusted closes from Yahoo Finance, install the optional downloader. The original date range starts on 2010-01-01 and excludes 2024-12-31. Each asset starts at its first available quote.

```bash
python -m pip install ".[market]"
python -m ma_study --download
```

To replay a saved snapshot or use your own data without contacting Yahoo, run the CSV mode.

```bash
python -m ma_study --csv results/yahoo/prices.csv --out results/replay
```

Use a wide CSV with header `Date,^GSPC,AAPL,GLD,BTC-USD,EURUSD=X`. Supply one row per ISO date and leave unavailable quotes blank. Include history on both sides of 2020-01-01. The downloader stops if a ticker fails. If the provider rate-limits requests, retry later or use a local snapshot.

## Inspect a run

Each source has its own folder under `results/`. Use `--out` to keep multiple runs. The Git ignore rules exclude price snapshots and generated results.

| Files | What to check |
| --- | --- |
| `holdout.csv`, `daily.csv` | Per-asset returns, risk, daily positions and model probabilities |
| `validation.csv`, `grid.csv` | Fold dates, selected windows, out-of-sample scores and full-sample sensitivity |
| `baseline.csv`, `bootstrap.csv` | Fixed-rule performance and simulated CAGR quantiles for the S&P 500 |
| `distribution.csv`, `correlations.csv`, `pca.csv`, `loadings.csv` | Shared-calendar return statistics, principal components and asset clusters |
| `prices.csv`, `run.json` | Exact input panel, checksum, data source and package versions |

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
ruff check .
```

The [tests](tests/) cover signal timing, forward-label leakage, walk-forward selection, missing tickers and offline replay. [Strategy definitions](ma_study/strategies.py) are separate from [experiment orchestration](ma_study/analysis.py).

## Credits

This repository builds on a group research project at The Hong Kong Polytechnic University, *A Systematic Analysis and Optimization of Moving Average Trading Strategies Across Diverse Market Assets*. The team conducted the original experiments and wrote the report together. Haoren Pan maintains this implementation.
