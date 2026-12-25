"""Pure calculations for price series used by stock_compare."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def total_return(prices: pd.Series) -> float:
    """Return the percentage change from the first to last valid price."""
    clean = prices.dropna()
    if len(clean) < 2 or clean.iloc[0] == 0:
        return math.nan
    return float(clean.iloc[-1] / clean.iloc[0] - 1)


def annualized_return(prices: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate compound annualized return from observed daily prices."""
    clean = prices.dropna()
    if len(clean) < 2 or clean.iloc[0] <= 0 or clean.iloc[-1] < 0:
        return math.nan
    years = (len(clean) - 1) / periods_per_year
    if years <= 0:
        return math.nan
    return float((clean.iloc[-1] / clean.iloc[0]) ** (1 / years) - 1)


def annualized_volatility(prices: pd.Series, periods_per_year: int = 252) -> float:
    """Calculate annualized sample volatility of daily returns."""
    returns = prices.pct_change().dropna()
    if len(returns) < 2:
        return math.nan
    return float(returns.std(ddof=1) * math.sqrt(periods_per_year))


def drawdown_series(prices: pd.Series) -> pd.Series:
    """Return drawdowns from each running peak."""
    clean = prices.dropna()
    return clean / clean.cummax() - 1


def max_drawdown(prices: pd.Series) -> tuple[float, Any, Any]:
    """Return worst drawdown, its peak date, and subsequent trough date."""
    dd = drawdown_series(prices)
    if dd.empty:
        return math.nan, pd.NaT, pd.NaT
    trough = dd.idxmin()
    peak_candidates = prices.loc[:trough].dropna()
    if peak_candidates.empty:
        return float(dd.loc[trough]), pd.NaT, trough
    peak = peak_candidates.idxmax()
    return float(dd.loc[trough]), peak, trough


def sharpe_ratio(prices: pd.Series, risk_free_rate: float = 0.0) -> float:
    """Calculate annualized Sharpe ratio from daily returns."""
    returns = prices.pct_change().dropna()
    if len(returns) < 2:
        return math.nan
    excess = returns - risk_free_rate / 252
    deviation = excess.std(ddof=1)
    if deviation == 0 or pd.isna(deviation):
        return math.nan
    return float(excess.mean() / deviation * math.sqrt(252))


def beta_correlation(prices: pd.Series, benchmark: pd.Series) -> tuple[float, float]:
    """Return OLS beta and correlation from aligned daily returns."""
    aligned = pd.concat([prices.pct_change(), benchmark.pct_change()], axis=1).dropna()
    if len(aligned) < 2:
        return math.nan, math.nan
    asset, market = aligned.iloc[:, 0], aligned.iloc[:, 1]
    variance = market.var(ddof=1)
    beta = float(asset.cov(market) / variance) if variance else math.nan
    correlation = float(asset.corr(market))
    return beta, correlation


def rsi(prices: pd.Series, period: int = 14) -> float:
    """Calculate the latest RSI using Wilder's exponentially smoothed gains."""
    delta = prices.astype(float).diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = losses.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    if avg_loss.iloc[-1] == 0:
        return 100.0 if avg_gain.iloc[-1] > 0 else 50.0
    return float(100 - 100 / (1 + avg_gain.iloc[-1] / avg_loss.iloc[-1]))


def info_value(info: dict[str, Any], key: str) -> float:
    """Return a numeric info field, or NaN when unavailable."""
    value = info.get(key)
    try:
        return float(value) if value is not None else math.nan
    except (TypeError, ValueError):
        return math.nan

