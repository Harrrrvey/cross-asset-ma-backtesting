"""Compact visual diagnostics for a completed study."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .data import BENCHMARK

COLORS = ["#526480", "#087e78", "#c6592c"]
LABELS = ["Buy & hold", "SMA 50/200", "Logistic"]


def plot(tables: dict[str, pd.DataFrame], target: Path, source: str) -> None:
    fig = Figure(figsize=(12, 8), layout="constrained")
    FigureCanvasAgg(fig)
    fig.suptitle(f"Moving-average backtests   /   {source}", fontsize=17, weight="bold")
    (curve, comparison), (heat, walk) = fig.subplots(2, 2)
    daily = tables["daily"].loc[BENCHMARK]
    for col, label, color in zip(["buy_hold", "sma", "logistic"], LABELS, COLORS, strict=True):
        curve.plot(daily.index, (1 + daily[col]).cumprod(), label=label, color=color, lw=1.4)
    curve.set_title("S&P 500  ·  Holdout growth of $1")
    curve.legend(frameon=False, fontsize=9)
    curve.tick_params(axis="x", labelrotation=25)

    sharpe = tables["holdout"].sharpe.unstack()[["buy_hold", "sma", "logistic"]]
    x = np.arange(len(sharpe))
    for i, col in enumerate(sharpe):
        comparison.bar(x + (i - 1) * 0.24, sharpe[col], width=0.23, color=COLORS[i])
    comparison.set_xticks(x, sharpe.index, rotation=15)
    comparison.axhline(0, color="#25344a", lw=0.8)
    comparison.set_title("Holdout Sharpe by asset")

    grid = tables["grid"]
    im = heat.imshow(grid.to_numpy(), cmap="viridis", aspect="auto")
    heat.set_xticks(range(len(grid.columns)), grid.columns)
    heat.set_yticks(range(len(grid.index)), grid.index)
    heat.set(
        xlabel="Long window", ylabel="Short window", title="S&P 500  ·  Full-sample Sharpe"
    )
    fig.colorbar(im, ax=heat, shrink=0.9)

    folds = tables["validation"].drop("holdout")
    x = np.arange(1, len(folds) + 1)
    for column, offset, color, label in [
        ("fixed_sharpe", -0.18, COLORS[1], "SMA 50/200"),
        ("selected_sharpe", 0.18, COLORS[2], "Training winner"),
    ]:
        walk.bar(x + offset, folds[column], width=0.34, color=color, label=label)
    walk.set(xticks=x, xlabel="Test fold", title="S&P 500  ·  Walk-forward Sharpe")
    walk.legend(frameon=False, fontsize=9)
    for ax in (curve, comparison, walk):
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#e1e6ec")
        ax.set_axisbelow(True)
    fig.savefig(target, dpi=150)
