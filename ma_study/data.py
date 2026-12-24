"""Daily adjusted closes. Missing dates stay missing across different markets."""

from pathlib import Path

import numpy as np
import pandas as pd

BENCHMARK = "^GSPC"
PER_YEAR = {BENCHMARK: 252, "AAPL": 252, "GLD": 252, "BTC-USD": 365, "EURUSD=X": 252}
START, END = "2010-01-01", "2024-12-31"  # Exclusive end, as in the original code.
SPLIT = pd.Timestamp("2020-01-01")


def validate(prices: pd.DataFrame) -> pd.DataFrame:
    """Require one row per date and a positive price for every observed quote."""
    missing = set(PER_YEAR).difference(prices.columns)
    if missing:
        raise ValueError(f"Missing adjusted close columns: {sorted(missing)}")
    frame = prices.loc[:, list(PER_YEAR)].astype(float).copy()
    frame.index = pd.to_datetime(frame.index, errors="raise")
    if frame.index.hasnans or frame.index.tz is not None or not frame.index.is_normalized:
        raise ValueError("Use timezone-free calendar dates without times.")
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError("Duplicate date or ticker.")
    if (frame <= 0).any().any() or np.isinf(frame.to_numpy()).any():
        raise ValueError("Observed prices must be finite and positive.")
    if frame.isna().all().any():
        raise ValueError("One or more tickers have no data.")
    return frame.sort_index().dropna(how="all").rename_axis("Date")


def read_csv(path: Path) -> pd.DataFrame:
    return validate(pd.read_csv(path, index_col="Date", float_precision="round_trip"))


def download() -> pd.DataFrame:
    """Retrieve all tickers together. Reject failed tickers instead of dropping them."""
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError(
            "Install the data extra with python -m pip install '.[market]'"
        ) from exc
    quotes = yf.download(
        list(PER_YEAR),
        start=START,
        end=END,
        auto_adjust=False,
        progress=False,
        group_by="column",
        threads=False,
        ignore_tz=True,
    )
    if quotes.empty or "Adj Close" not in quotes:
        raise ValueError("Yahoo returned no adjusted closes. Retry later or use --csv.")
    return validate(quotes["Adj Close"])


def demo() -> pd.DataFrame:
    """Generate synthetic paths solely for offline checks of the analysis pipeline."""
    rng = np.random.default_rng(2233)
    dates = pd.date_range(START, END, inclusive="left")
    market = rng.normal(size=len(dates))
    prices = {}
    for ticker, sigma, beta in zip(
        PER_YEAR,
        [0.011, 0.018, 0.010, 0.037, 0.006],
        [0.90, 0.75, 0.10, 0.15, -0.15],
        strict=True,
    ):
        shock = beta * market + np.sqrt(1 - beta**2) * rng.normal(size=len(dates))
        path = pd.Series(0.0002 + sigma * shock, index=dates)
        if ticker == "BTC-USD":
            path = path.loc["2014-09-17":]
        else:
            path = path[dates.weekday < 5]
        prices[ticker] = 100 * np.exp(path.cumsum())
    return validate(pd.DataFrame(prices))
