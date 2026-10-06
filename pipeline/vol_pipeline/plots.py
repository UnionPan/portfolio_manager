"""Figures logged with each training run (MLflow UI: run -> Artifacts -> plots/)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from core import volmodels as vm


def qlike_by_sector(by_sector: pd.DataFrame) -> Figure:
    """Grouped bars: one group per sector, one bar per model (lower is better)."""
    df = by_sector.sort_values(by_sector.columns[0])
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(df) + 1.5))
    height = 0.8 / len(df.columns)
    y = np.arange(len(df))
    for i, model in enumerate(df.columns):
        ax.barh(y + i * height, df[model], height=height, label=model)
    ax.set_yticks(y + 0.4 - height / 2, df.index)
    ax.invert_yaxis()
    ax.set_xlabel("QLIKE, out of sample (lower is better)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def forecast_vs_realized(preds: pd.DataFrame, symbols: list[str], models: list[str],
                         horizon: int, sessions: int = 250) -> Figure:
    """Annualized vol: realized over the next `horizon` days vs each model's forecast."""
    fig, axes = plt.subplots(len(symbols), 1, figsize=(10, 2.6 * len(symbols)), sharex=False, squeeze=False)
    for ax, sym in zip(axes[:, 0], symbols, strict=True):
        p = preds[preds["symbol"] == sym].sort_values("date").tail(sessions)
        ax.plot(p["date"], vm.annualized_vol(p["target"], horizon), color="0.7", lw=0.8, label="realized")
        for m in models:
            ax.plot(p["date"], vm.annualized_vol(p[m], horizon), lw=1.3, label=m)
        ax.set_title(sym, loc="left", fontsize=10)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def calibration(preds: pd.DataFrame, models: list[str], horizon: int, bins: int = 10) -> Figure:
    """Forecast deciles: mean forecast vol vs mean realized vol (on the diagonal = calibrated)."""
    fig, ax = plt.subplots(figsize=(6, 5.4))
    top = 0.0
    for m in models:
        decile = pd.qcut(preds[m].rank(method="first"), bins, labels=False)
        g = preds.groupby(decile).agg(f=(m, "mean"), y=("target", "mean"))
        fx, fy = vm.annualized_vol(g["f"], horizon), vm.annualized_vol(g["y"], horizon)
        ax.plot(fx, fy, marker="o", lw=1.4, label=m)
        top = max(top, float(fx.max()), float(fy.max()))
    ax.plot([0, top * 1.05], [0, top * 1.05], color="0.6", lw=0.8, ls="--", label="calibrated")
    ax.set_xlabel(f"forecast vol, next {horizon} sessions (decile mean, annualized)")
    ax.set_ylabel("realized vol (decile mean, annualized)")
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig
