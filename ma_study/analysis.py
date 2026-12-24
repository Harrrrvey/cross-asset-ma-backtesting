"""Chronological model selection, resampling and descriptive analysis."""

from itertools import product

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from .data import BENCHMARK, PER_YEAR, SPLIT
from .strategies import SHORT, LONG, crossover, held_out, metrics

SHORTS = range(20, 101, 10)
LONGS = range(120, 301, 20)


def grid_returns(price: pd.Series) -> pd.DataFrame:
    """Precompute causal returns once. Every rule starts after the longest warm-up."""
    market = price.pct_change()
    rules = {
        (short, long): market * crossover(price, short, long)
        for short, long in product(SHORTS, LONGS)
    }
    grid = pd.DataFrame(rules).iloc[max(LONGS) :]
    grid.columns.names = ["short", "long"]
    return grid


def scores(grid: pd.DataFrame) -> pd.Series:
    vol = grid.std()
    return np.sqrt(252) * grid.mean() / vol.where(vol > 0)


def evaluate_split(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    if len(train) < 2 or len(test) < 2 or train.index[-1] >= test.index[0]:
        raise ValueError("Need disjoint, chronological training and test periods.")
    ranking = scores(train).dropna()
    if ranking.empty:
        raise ValueError("No training rule has a defined Sharpe ratio.")
    best = ranking.idxmax()
    out = scores(test)
    return {
        "train_start": train.index[0],
        "train_end": train.index[-1],
        "test_start": test.index[0],
        "test_end": test.index[-1],
        "short": best[0],
        "long": best[1],
        "train_sharpe": ranking.loc[best],
        "selected_sharpe": out.loc[best],
        "fixed_sharpe": out.loc[(SHORT, LONG)],
    }


def validation(price: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    grid = grid_returns(price)
    pre = grid.index < SPLIT
    rows = {"holdout": evaluate_split(grid.loc[pre], grid.loc[~pre])}
    for i, (train, test) in enumerate(TimeSeriesSplit(n_splits=5).split(grid), start=1):
        rows[f"fold_{i}"] = evaluate_split(grid.iloc[train], grid.iloc[test])
    return pd.DataFrame(rows).T.rename_axis("period"), scores(grid).unstack()


def bootstrap(returns: pd.Series, draws: int = 5000, seed: int = 42) -> pd.Series:
    """IID bootstrap of realized strategy returns, in memory-bounded batches."""
    rng = np.random.default_rng(seed)
    log_returns = np.log1p(returns.to_numpy())
    result = np.empty(draws)
    for start in range(0, draws, 128):
        batch = min(128, draws - start)
        samples = rng.choice(log_returns, size=(batch, len(log_returns)))
        result[start : start + batch] = np.expm1(252 * samples.mean(axis=1))
    return pd.Series(result, name="cagr")


def explore(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    # Synchronize prices before differencing to give each column the same intervals.
    common = prices.dropna().pct_change().dropna()
    if len(common) < 3 or (common.std() == 0).any():
        raise ValueError("Need overlapping observations with variable returns for PCA.")
    scaled = StandardScaler().fit_transform(common)
    pca = PCA(n_components=2, svd_solver="full").fit(scaled)
    loadings = pd.DataFrame(
        pca.components_.T * np.sqrt(pca.explained_variance_),
        columns=["PC1", "PC2"],
        index=prices.columns,
    )
    # Each row passed to KMeans represents one asset, not one market date.
    loadings["cluster"] = KMeans(n_clusters=2, n_init=10, random_state=42).fit_predict(scaled.T)
    stats = common.agg(["mean", "std", "skew", "kurt"]).T
    return {
        "distribution": stats,
        "correlations": common.corr(),
        "loadings": loadings,
        "pca": pd.DataFrame(
            {"explained_variance_ratio": pca.explained_variance_ratio_}, index=["PC1", "PC2"]
        ),
    }


def study(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Use individual trading calendars for trading, common dates only for exploration."""
    summary, paths = [], {}
    for ticker, periods in PER_YEAR.items():
        path = held_out(prices[ticker].dropna(), SPLIT)
        paths[ticker] = path
        for strategy in ("buy_hold", "sma", "logistic"):
            summary.append(
                {
                    "asset": ticker,
                    "strategy": strategy,
                    "start": path.index[0],
                    "end": path.index[-1],
                    "observations": len(path),
                    **metrics(path[strategy], periods),
                }
            )

    index = prices[BENCHMARK].dropna()
    market = index.pct_change().iloc[LONG:]
    fixed = market * crossover(index).loc[market.index]
    trials = bootstrap(fixed)
    baseline = pd.DataFrame({"buy_hold": metrics(market), "sma": metrics(fixed)}).T
    tests, grid = validation(index)
    return {
        "holdout": pd.DataFrame(summary).set_index(["asset", "strategy"]),
        "daily": pd.concat(paths, names=["asset", "Date"]),
        "baseline": baseline,
        "validation": tests,
        "grid": grid,
        "bootstrap": trials.quantile([0.025, 0.5, 0.975]).rename_axis("quantile").to_frame(),
        **explore(prices),
    }
