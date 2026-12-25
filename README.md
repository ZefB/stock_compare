# stock_compare

`stock_compare` is a personal research CLI that compares historical, adjusted daily closing prices for two or more stocks. It uses free Yahoo Finance data through `yfinance`; no API keys are required. It does not make price predictions or trading recommendations.

## Requirements

- Python 3.11 or newer
- `yfinance`, `pandas`, `numpy`, and `matplotlib`
- `pytest` to run the test suite

Install dependencies from the project directory:

```bash
python -m pip install -r requirements.txt
python -m pip install pytest
```

## Examples

Run the default comparison (PLTR and LMT vs SPY, three years, €266):

```bash
python -m stock_compare.main
```

Specify stocks, time period, budget, or output directory:

```bash
python -m stock_compare.main --tickers AAPL MSFT NVDA --benchmark SPY --years 5 --budget-eur 500 --output-dir ./research
```

The tool prints a side-by-side table, writes `metrics.csv`, and saves normalized price, drawdown, rolling 90-day volatility, and rolling benchmark-correlation charts in the output directory. Missing prices and metadata are shown as `n/a` where possible. Budget estimates ignore broker fees, currency conversion fees, and taxes.

## Tests

```bash
python -m pytest
```

The Sharpe ratio assumes a 0% risk-free rate as a simplification. All outputs are historical analysis, not financial advice.
