"""Chart generation for stock_compare."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .metrics import drawdown_series


def save_charts(prices: pd.DataFrame, benchmark: str, output_dir: Path) -> None:
    """Save normalized price, drawdown, volatility, and correlation charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    available = prices.dropna(how="all", axis=1)
    if available.empty:
        return
    benchmark_series = available[benchmark] if benchmark in available else None
    assets = [col for col in available if col != benchmark]

    fig, ax = plt.subplots(figsize=(11, 6))
    for symbol in assets + ([benchmark] if benchmark_series is not None else []):
        series = available[symbol].dropna()
        if not series.empty and series.iloc[0] != 0:
            ax.plot(series.index, series / series.iloc[0] * 100, label=symbol)
    ax.set(title="Normalized adjusted close (start = 100)", xlabel="Date", ylabel="Index (100 = start)")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(output_dir / "normalized_price.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for symbol in assets:
        series = available[symbol].dropna()
        dd = drawdown_series(series)
        ax.plot(dd.index, dd, label=symbol)
    ax.set(title="Drawdown curves", xlabel="Date", ylabel="Drawdown")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(output_dir / "drawdowns.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    for symbol in assets:
        series = available[symbol].dropna()
        vol = series.pct_change().rolling(90).std() * (252 ** .5)
        ax.plot(vol.index, vol, label=symbol)
    ax.set(title="Rolling 90-day annualized volatility", xlabel="Date", ylabel="Volatility")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(output_dir / "rolling_volatility.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    if benchmark_series is not None:
        for symbol in assets:
            pair = pd.concat([available[symbol].pct_change(), benchmark_series.pct_change()], axis=1).dropna()
            corr = pair.iloc[:, 0].rolling(90).corr(pair.iloc[:, 1])
            ax.plot(corr.index, corr, label=f"{symbol} vs {benchmark}")
    ax.set(title="Rolling 90-day correlation with benchmark", xlabel="Date", ylabel="Correlation")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(output_dir / "rolling_correlation.png", dpi=150); plt.close(fig)

