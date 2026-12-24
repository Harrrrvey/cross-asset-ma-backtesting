"""Regression tests for time alignment, selection and risk measures."""

import numpy as np
import pandas as pd
import pytest

from ma_study.analysis import bootstrap, evaluate_split, grid_returns, validation
from ma_study.data import BENCHMARK, SPLIT, demo
from ma_study.strategies import crossover, held_out, logistic_forecast, metrics


@pytest.fixture(scope="module")
def index():
    return demo()[BENCHMARK].dropna()


def test_crossover_is_lagged_and_ties_are_flat():
    price = pd.Series([1, 1, 1, 4, 1, 1, 1, 1])
    np.testing.assert_equal(
        crossover(price, 1, 3).to_numpy(), [np.nan, np.nan, np.nan, 0, 1, 0, 0, 0]
    )
    with pytest.raises(ValueError):
        crossover(price, 3, 3)


def test_sharpe_and_first_day_loss():
    returns = pd.Series([-0.2, 0.25])
    result = metrics(returns, 2)
    assert result["max_drawdown"] == pytest.approx(-0.2)
    assert result["total_return"] == pytest.approx(0)
    assert result["sharpe"] == pytest.approx(1 / 9)
    assert np.isnan(metrics(pd.Series([0.0, 0.0]))["sharpe"])


def test_model_never_learns_from_test_prices(index):
    expected = logistic_forecast(index, SPLIT)
    changed = index.copy()
    changed.loc[SPLIT:] *= 0.1
    # A label crossing the boundary would change the first fitted prediction.
    assert logistic_forecast(changed, SPLIT).iloc[0] == pytest.approx(expected.iloc[0])
    changed = index.copy()
    cutoff = expected.index[125]
    changed.loc[cutoff:] *= 3
    pd.testing.assert_series_equal(
        logistic_forecast(changed, SPLIT).loc[:cutoff], expected.loc[:cutoff]
    )


def test_holdout_retains_history_and_unlabelled_tail(index):
    result = held_out(index, SPLIT)
    assert result.index.equals(index.loc[SPLIT:].index)
    assert result.notna().all().all()
    pd.testing.assert_series_equal(
        result.sma_position, crossover(index).loc[SPLIT:], check_names=False
    )
    np.testing.assert_allclose(result.buy_hold, index.pct_change().loc[SPLIT:])


def test_equal_grid_periods_and_fold_boundaries(index):
    grid = grid_returns(index)
    assert grid.shape == (len(index) - 300, 90)
    assert not grid.isna().any().any()
    audit, heatmap = validation(index)
    folds = audit.iloc[1:]
    assert len(folds) == 5
    assert heatmap.shape == (9, 10)
    assert (audit.train_end < audit.test_start).all()
    assert folds.train_start.nunique() == 1
    assert list(folds.train_end.iloc[1:]) == list(folds.test_end.iloc[:-1])
    expected = metrics(grid.loc[SPLIT:, (50, 200)])["sharpe"]
    assert audit.loc["holdout", "fixed_sharpe"] == pytest.approx(expected)


def test_winner_is_chosen_on_training_data_only(index):
    grid = grid_returns(index)
    train = grid.loc[grid.index < SPLIT]
    test = grid.loc[SPLIT:]
    a = evaluate_split(train, test)
    b = evaluate_split(train, -test)
    assert (a["short"], a["long"]) == (b["short"], b["long"])
    assert b["selected_sharpe"] == pytest.approx(-a["selected_sharpe"])
    with pytest.raises(ValueError, match="disjoint"):
        evaluate_split(test, test)


def test_bootstrap_is_reproducible(index):
    returns = index.pct_change().dropna()
    pd.testing.assert_series_equal(bootstrap(returns, 129), bootstrap(returns, 129))
