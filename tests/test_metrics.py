"""Tests for pure stock comparison metrics."""

import math

import pandas as pd

from stock_compare.metrics import annualized_volatility, max_drawdown, rsi, total_return


def test_total_return() -> None:
    """Return is measured from first to last price."""
    assert total_return(pd.Series([100.0, 110.0, 125.0])) == 0.25


def test_max_drawdown_known_series() -> None:
    """Identify the peak and trough of a known 40% drawdown."""
    prices = pd.Series([100.0, 120.0, 90.0, 60.0, 80.0], index=pd.date_range("2024-01-01", periods=5))
    value, peak, trough = max_drawdown(prices)
    assert value == -0.5
    assert peak == prices.index[1]
    assert trough == prices.index[3]


def test_rsi_bounds() -> None:
    """RSI stays in its conventional 0 to 100 range."""
    value = rsi(pd.Series([float(i) for i in range(1, 40)]))
    assert 0 <= value <= 100


def test_constant_series_volatility_is_zero() -> None:
    """A constant price series has no daily return volatility."""
    assert annualized_volatility(pd.Series([100.0] * 20)) == 0.0

