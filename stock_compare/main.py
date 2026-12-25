"""Command-line stock comparison using Yahoo Finance history."""

from __future__ import annotations

import argparse
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import yfinance as yf

from .charts import save_charts
from .metrics import annualized_return, annualized_volatility, beta_correlation, info_value, max_drawdown, rsi, sharpe_ratio, total_return

DISCLAIMER = "Educational analysis based on historical data. Not financial advice. Past performance does not predict future results."
INFO_FIELDS = {
    "market_cap": "marketCap", "trailing_pe": "trailingPE", "forward_pe": "forwardPE",
    "price_sales": "priceToSalesTrailing12Months", "dividend_yield": "dividendYield",
    "profit_margin": "profitMargins", "revenue_growth": "revenueGrowth",
}


def _download(symbols: list[str], start: datetime, end: datetime) -> pd.DataFrame:
    """Download adjusted close histories, returning an empty frame on failure."""
    try:
        raw = yf.download(symbols, start=start, end=end, auto_adjust=True, progress=False, group_by="column", threads=False)
        if raw is None or raw.empty:
            return pd.DataFrame()
        if isinstance(raw.columns, pd.MultiIndex):
            level_values = raw.columns.get_level_values(0)
            if "Close" in level_values:
                prices = raw["Close"]
            else:
                prices = raw.xs("Close", axis=1, level=1) if "Close" in raw.columns.get_level_values(1) else pd.DataFrame()
        elif "Close" in raw.columns:
            prices = raw[["Close"]].rename(columns={"Close": symbols[0]})
        else:
            prices = pd.DataFrame()
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=symbols[0])
        if len(symbols) == 1 and symbols[0] not in prices.columns and len(prices.columns) == 1:
            prices.columns = [symbols[0]]
        return prices
    except Exception as exc:
        print(f"Warning: price download failed: {exc}")
        return pd.DataFrame()


def _safe_info(symbol: str) -> dict[str, Any]:
    """Fetch ticker metadata while tolerating network and schema failures."""
    try:
        info = yf.Ticker(symbol).info
        return info if isinstance(info, dict) else {}
    except Exception:
        return {}


def _fmt(value: Any, percent: bool = False) -> str:
    """Format numbers for readable output, using n/a for missing values."""
    try:
        number = float(value)
        if not math.isfinite(number):
            return "n/a"
        if percent:
            return f"{number:.1%}"
        return f"{number:,.2f}"
    except (TypeError, ValueError):
        return "n/a"


def compare(tickers: list[str], benchmark: str, years: int, budget_eur: float, output_dir: Path) -> tuple[pd.DataFrame, str]:
    """Build per-ticker metric rows, CSV, charts, and budget summary."""
    symbols = list(dict.fromkeys([s.upper() for s in tickers] + [benchmark.upper(), "EURUSD=X"]))
    end = datetime.now()
    start = end - timedelta(days=365 * max(years, 1) + 240)
    prices = _download(symbols, start, end).sort_index()
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    output_dir.mkdir(parents=True, exist_ok=True)
    benchmark = benchmark.upper()
    benchmark_series = prices[benchmark].dropna() if benchmark in prices else pd.Series(dtype=float)
    rows: list[dict[str, Any]] = []
    budget_rows: list[tuple[str, float, float, float]] = []
    fx_series = prices["EURUSD=X"].dropna() if "EURUSD=X" in prices else pd.Series(dtype=float)
    usd_budget = budget_eur * float(fx_series.iloc[-1]) if not fx_series.empty else math.nan

    for symbol in [s.upper() for s in tickers]:
        series = prices[symbol].dropna() if symbol in prices else pd.Series(dtype=float)
        cutoff_1y = end - timedelta(days=365)
        cutoff_period = end - timedelta(days=365 * years)
        p1 = series[series.index >= pd.Timestamp(cutoff_1y)]
        pn = series[series.index >= pd.Timestamp(cutoff_period)]
        dd, peak, trough = max_drawdown(pn)
        beta, corr = beta_correlation(series, benchmark_series)
        paired_returns = pd.concat([prices[symbol].pct_change(), prices[benchmark].pct_change()], axis=1).dropna() if symbol in prices and benchmark in prices else pd.DataFrame()
        rolling_corr = paired_returns.iloc[:, 0].rolling(90).corr(paired_returns.iloc[:, 1]).dropna() if not paired_returns.empty else pd.Series(dtype=float)
        last_price = float(series.iloc[-1]) if not series.empty else math.nan
        whole = int(usd_budget // last_price) if math.isfinite(usd_budget) and math.isfinite(last_price) and last_price > 0 else math.nan
        fractional = usd_budget / last_price if math.isfinite(usd_budget) and math.isfinite(last_price) and last_price > 0 else math.nan
        budget_rows.append((symbol, last_price, whole, fractional))
        row: dict[str, Any] = {
            "ticker": symbol, "latest_price_usd": last_price,
            "total_return_1y": total_return(p1), "total_return_period": total_return(pn),
            "annualized_return": annualized_return(pn), "annualized_volatility": annualized_volatility(pn),
            "max_drawdown": dd, "drawdown_peak_date": peak, "drawdown_trough_date": trough,
            "sharpe_rf_0_simplification": sharpe_ratio(pn), "beta_vs_benchmark": beta,
            "correlation_vs_benchmark": corr,
            "rolling_90d_correlation_vs_benchmark": float(rolling_corr.iloc[-1]) if not rolling_corr.empty else math.nan,
        }
        for window in (50, 200):
            average = float(series.tail(window).mean()) if len(series) >= window else math.nan
            row[f"ma_{window}"] = average
            row[f"price_vs_ma_{window}"] = ("above" if last_price > average else "below") if math.isfinite(last_price) and math.isfinite(average) else "n/a"
        row["rsi_14"] = rsi(series) if len(series) > 14 else math.nan
        info = _safe_info(symbol)
        for output_key, info_key in INFO_FIELDS.items():
            row[output_key] = info_value(info, info_key)
        rows.append(row)

    result = pd.DataFrame(rows)
    if not result.empty:
        result.to_csv(output_dir / "metrics.csv", index=False)
    else:
        pd.DataFrame(columns=["ticker"]).to_csv(output_dir / "metrics.csv", index=False)
    chart_prices = prices[[s for s in [*tickers, benchmark] if s in prices]].copy() if not prices.empty else pd.DataFrame()
    if not chart_prices.empty:
        save_charts(chart_prices, benchmark, output_dir)

    pair_corrs: list[tuple[str, str, float]] = []
    return_series = prices.pct_change()
    ticker_list = [s.upper() for s in tickers]
    for i, first in enumerate(ticker_list):
        for second in ticker_list[i + 1:]:
            paired = return_series[[first, second]].dropna() if first in return_series and second in return_series else pd.DataFrame()
            rolling = paired.iloc[:, 0].rolling(90).corr(paired.iloc[:, 1]).dropna() if not paired.empty else pd.Series(dtype=float)
            value = float(rolling.iloc[-1]) if not rolling.empty else math.nan
            pair_corrs.append((first, second, value))

    report = _make_report(result, benchmark, years, budget_eur, usd_budget, budget_rows, pair_corrs)
    return result, report


def _make_report(rows: pd.DataFrame, benchmark: str, years: int, budget: float, usd_budget: float, budget_rows: list[tuple[str, float, float, float]], pairs: list[tuple[str, str, float]]) -> str:
    """Format side-by-side terminal tables and requested disclaimer."""
    lines = [f"STOCK_COMPARE | benchmark: {benchmark} | period: {years} years", "", "Performance and risk"]
    fields = [
        ("Total return (1y)", "total_return_1y", True), (f"Total return ({years}y)", "total_return_period", True),
        ("Annualized return", "annualized_return", True), ("Annualized volatility", "annualized_volatility", True),
        ("Max drawdown", "max_drawdown", True), ("Drawdown peak to trough", "drawdown_peak_date", False),
        ("Sharpe (0% risk-free simplification)", "sharpe_rf_0_simplification", False),
        (f"Beta vs {benchmark}", "beta_vs_benchmark", False), (f"Correlation vs {benchmark}", "correlation_vs_benchmark", False),
        ("Latest price (USD)", "latest_price_usd", False), ("50-day MA / position", "ma_50", False),
        ("200-day MA / position", "ma_200", False), ("RSI (14)", "rsi_14", False),
    ]
    tickers = rows["ticker"].tolist() if not rows.empty else []
    col_width = 25
    header = f"{'Metric':43}" + "".join(f"{t:>{col_width}}" for t in tickers)
    lines.append(header); lines.append("-" * len(header))
    for label, key, percent in fields:
        vals = []
        for _, row in rows.iterrows():
            if key == "drawdown_peak_date":
                peak, trough = row.get("drawdown_peak_date"), row.get("drawdown_trough_date")
                val = f"{peak:%Y-%m-%d} to {trough:%Y-%m-%d}" if pd.notna(peak) and pd.notna(trough) else "n/a"
            elif key in ("ma_50", "ma_200"):
                window = key.split("_")[1]
                val = f"{_fmt(row[key])} ({row.get('price_vs_ma_' + window, 'n/a')})"
            else:
                val = _fmt(row.get(key), percent=percent)
            vals.append(val)
        lines.append(f"{label:43}" + "".join(f"{v:>{col_width}}" for v in vals))
    lines.extend(["", "Valuation and business data (Yahoo Finance .info)"])
    for key, label, percent in [("market_cap", "Market cap", False), ("trailing_pe", "Trailing P/E", False), ("forward_pe", "Forward P/E", False), ("price_sales", "Price/sales", False), ("dividend_yield", "Dividend yield", True), ("profit_margin", "Profit margin", True), ("revenue_growth", "Revenue growth", True)]:
        lines.append(f"{label:43}" + "".join(f"{_fmt(row.get(key), percent):>{col_width}}" for _, row in rows.iterrows()))
    lines.extend(["", "Rolling 90-day correlations (latest)"])
    for _, row in rows.iterrows():
        lines.append(f"{row['ticker']} vs {benchmark}: {_fmt(row.get('rolling_90d_correlation_vs_benchmark'))}")
    for first, second, corr in pairs:
        lines.append(f"{first} vs {second}: {_fmt(corr)}")
    lines.extend(["", f"Budget helper: EUR {budget:,.2f} ~ USD {_fmt(usd_budget)} (latest EURUSD=X)"])
    lines.append(f"{'Ticker':12}{'Price USD':>14}{'Whole shares':>16}{'Fractional shares':>21}")
    for symbol, price, whole, fractional in budget_rows:
        whole_text = str(whole) if isinstance(whole, int) else "n/a"
        lines.append(f"{symbol:12}{_fmt(price):>14}{whole_text:>16}{_fmt(fractional):>21}")
    lines.extend(["Note: Budget estimate ignores broker fees, currency conversion fees, and taxes.", "Sharpe ratio uses a 0% risk-free rate as a simplification.", "", DISCLAIMER])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Parse command-line options and run the stock comparison."""
    parser = argparse.ArgumentParser(description="Compare historical stock data for personal research.")
    parser.add_argument("--tickers", nargs="+", default=["PLTR", "LMT"], help="One or more ticker symbols (default: PLTR LMT)")
    parser.add_argument("--benchmark", default="SPY")
    parser.add_argument("--years", type=int, default=3)
    parser.add_argument("--budget-eur", type=float, default=266)
    parser.add_argument("--output-dir", type=Path, default=Path("./output"))
    args = parser.parse_args(argv)
    if args.years < 1:
        parser.error("--years must be at least 1")
    _, report = compare(args.tickers, args.benchmark, args.years, args.budget_eur, args.output_dir)
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

