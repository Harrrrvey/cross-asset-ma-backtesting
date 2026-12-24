"""All positions are indexed by the date on which the return is earned."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SHORT, LONG = 50, 200
HORIZON, THRESHOLD = 20, 0.55


def crossover(price: pd.Series, short: int = SHORT, long: int = LONG) -> pd.Series:
    if not 0 < short < long:
        raise ValueError("Expected 0 < short < long.")
    fast, slow = price.rolling(short).mean(), price.rolling(long).mean()
    return (fast > slow).astype(float).shift(1).where(slow.shift(1).notna())


def features(price: pd.Series) -> pd.DataFrame:
    fast, slow = price.rolling(SHORT).mean(), price.rolling(LONG).mean()
    return pd.DataFrame(
        {
            "spread": (fast - slow) / price,
            "deviation": (price - slow) / price,
            "volatility": price.pct_change().rolling(SHORT).std(),
        }
    )


def logistic_forecast(price: pd.Series, split: pd.Timestamp) -> pd.Series:
    """Fit once. Date t in the output uses information available at close t-1."""
    x = features(price)
    # Truncate BEFORE shifting so even the final training label ends before the split.
    history = price.loc[price.index < split]
    future = history.shift(-HORIZON)
    train = x.dropna().index.intersection(future.dropna().index)
    y = (future.loc[train] > history.loc[train]).astype(int)
    if y.nunique() != 2:
        raise ValueError(f"{price.name}: need more pre-split history with both target classes.")
    model = make_pipeline(
        StandardScaler(), LogisticRegression(solver="liblinear", random_state=42)
    )
    model.fit(x.loc[train], y)
    # The last observations still have features even when future labels are unknown.
    test = x.shift(1).loc[price.index >= split]
    prob = model.predict_proba(test)[:, 1]
    return pd.Series(prob, index=test.index, name="probability_up")


def held_out(price: pd.Series, split: pd.Timestamp) -> pd.DataFrame:
    """Align all strategies to the same set of realized returns for this asset."""
    if (price.index >= split).sum() < 2:
        raise ValueError(f"{price.name}: need at least two observations after the split.")
    forecast = logistic_forecast(price, split)
    market = price.pct_change().loc[forecast.index]
    position = crossover(price).loc[forecast.index]
    logistic = (forecast > THRESHOLD).astype(float)
    return pd.DataFrame(
        {
            "buy_hold": market,
            "sma": market * position,
            "logistic": market * logistic,
            "logistic_position": logistic,
            "sma_position": position,
            "probability_up": forecast,
        }
    )


def metrics(returns: pd.Series, periods: int = 252) -> dict[str, float]:
    r = returns.to_numpy(dtype=float)
    if len(r) < 2 or not np.isfinite(r).all() or (r <= -1).any():
        raise ValueError("Expected at least two finite simple returns above -100%.")
    wealth = np.r_[1.0, (1 + r).cumprod()]
    sigma = r.std(ddof=1)
    annual_vol = sigma * np.sqrt(periods)
    cagr = np.expm1(np.log1p(r).mean() * periods)
    return {
        "total_return": wealth[-1] - 1,
        "cagr": cagr,
        "volatility": annual_vol,
        "sharpe": r.mean() * periods / annual_vol if np.ptp(r) > 0 else np.nan,
        "max_drawdown": (wealth / np.maximum.accumulate(wealth) - 1).min(),
    }
