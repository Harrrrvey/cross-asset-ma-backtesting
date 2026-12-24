"""Offline contract tests for both data sources and the end-to-end CLI."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from ma_study.__main__ import main
from ma_study.data import BENCHMARK, demo, download, read_csv, validate


def test_rejects_incomplete_downloads(monkeypatch):
    panel = demo()
    quotes = pd.concat({"Adj Close": panel}, axis=1)
    monkeypatch.setitem(
        sys.modules, "yfinance", SimpleNamespace(download=lambda *a, **kw: quotes)
    )
    pd.testing.assert_frame_equal(download(), panel)
    quotes[("Adj Close", BENCHMARK)] = np.nan
    with pytest.raises(ValueError, match="no data"):
        download()


def test_price_validation():
    panel = demo()
    with pytest.raises(ValueError, match="Missing"):
        validate(panel.drop(columns=BENCHMARK))
    with pytest.raises(ValueError, match="Duplicate"):
        validate(pd.concat([panel, panel.iloc[:1]]))
    panel.iloc[0, 0] = -1
    with pytest.raises(ValueError, match="positive"):
        validate(panel)


def test_offline_run_and_csv_replay(tmp_path):
    example, replay = tmp_path / "example", tmp_path / "replay"
    main(["--demo", "--out", str(example)])
    snapshot = example / "prices.csv"
    pd.testing.assert_frame_equal(
        read_csv(snapshot), demo(), check_freq=False, check_exact=True
    )
    main(["--csv", str(snapshot), "--out", str(replay)])
    assert json.loads((example / "run.json").read_text())["source"] == "Synthetic demo"
    assert (example / "overview.png").read_bytes().startswith(b"\x89PNG")
    assert len(pd.read_csv(example / "holdout.csv")) == 15
    assert len(pd.read_csv(example / "loadings.csv")) == 5
    for name in ["daily", "holdout", "validation", "bootstrap", "grid"]:
        assert (example / f"{name}.csv").read_bytes() == (replay / f"{name}.csv").read_bytes()
