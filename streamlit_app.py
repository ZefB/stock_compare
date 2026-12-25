"""Browser dashboard for the stock_compare research tool."""

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from stock_compare.main import DISCLAIMER, compare

st.set_page_config(page_title="Stock Compare", layout="wide")
st.title("Stock Compare")
st.write("Compare historical stock data from Yahoo Finance.")

with st.form("comparison"):
    raw_tickers = st.text_input("Stock tickers (separate with spaces or commas)", "PLTR LMT")
    benchmark = st.text_input("Benchmark ticker", "SPY").strip().upper()
    years = st.slider("Years of history", 1, 10, 3)
    budget = st.number_input("Budget in EUR", min_value=0.0, value=266.0, step=10.0)
    submitted = st.form_submit_button("Compare stocks")

if submitted:
    tickers = list(dict.fromkeys(raw_tickers.replace(",", " ").upper().split()))
    if len(tickers) < 2 or not benchmark:
        st.error("Enter at least two different tickers and a benchmark.")
    else:
        with st.spinner("Downloading historical data..."):
            try:
                with TemporaryDirectory() as folder:
                    output = Path(folder)
                    metrics, report = compare(tickers, benchmark, years, budget, output)
                    st.subheader("Comparison")
                    st.dataframe(metrics, use_container_width=True)
                    st.download_button("Download metrics CSV", (output / "metrics.csv").read_bytes(), "metrics.csv", "text/csv", on_click="ignore")
                    st.subheader("Report and budget helper")
                    st.code(report, language=None)
                    for filename, label in [("normalized_price.png", "Normalized prices"), ("drawdowns.png", "Drawdowns"), ("rolling_volatility.png", "Rolling volatility"), ("rolling_correlation.png", "Benchmark correlation")]:
                        if (output / filename).exists():
                            st.image(str(output / filename), caption=label)
            except Exception as exc:
                st.error(f"Could not complete the comparison: {exc}")
st.caption(DISCLAIMER)
