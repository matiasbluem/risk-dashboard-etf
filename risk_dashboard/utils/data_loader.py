"""
utils/data_loader.py
====================
Handles downloading and caching of historical price data via yfinance.
Prices are returned as a multi-column DataFrame (one column per ticker).
Caching uses st.cache_data so Streamlit only re-fetches on parameter changes.
"""

import streamlit as st
import pandas as pd
import yfinance as yf


# ── Asset universe ────────────────────────────────────────────────────────────
ASSET_UNIVERSE: dict[str, str] = {
    # Canadian broad-market ETFs
    "XEQT.TO": "iShares Core Equity ETF Portfolio",
    "VFV.TO":  "Vanguard S&P 500 ETF (CAD)",
    "XIU.TO":  "iShares S&P/TSX 60 ETF",
    "ZEB.TO":  "BMO Equal Weight Banks ETF",
    "XIC.TO":  "iShares Core S&P/TSX Capped Composite ETF",
    "XBB.TO":  "iShares Core Canadian Universe Bond ETF",
    "ZAG.TO":  "BMO Aggregate Bond Index ETF",
    "XRE.TO":  "iShares S&P/TSX Capped REIT ETF",
    "HXT.TO":  "Horizons S&P/TSX 60 Index ETF",
    # Canadian bank stocks
    "TD.TO":   "Toronto-Dominion Bank",
    "RY.TO":   "Royal Bank of Canada",
    "BNS.TO":  "Bank of Nova Scotia",
    "BMO.TO":  "Bank of Montreal",
    "CM.TO":   "CIBC",
    "NA.TO":   "National Bank of Canada",
    # Canadian energy
    "ENB.TO":  "Enbridge Inc.",
    "SU.TO":   "Suncor Energy",
    "CNQ.TO":  "Canadian Natural Resources",
    # Canadian telecom / consumer
    "BCE.TO":  "BCE Inc.",
    "T.TO":    "TELUS Corporation",
    "CP.TO":   "Canadian Pacific Kansas City",
    # US ETFs (USD)
    "SPY":     "SPDR S&P 500 ETF",
    "QQQ":     "Invesco NASDAQ-100 ETF",
    "IWM":     "iShares Russell 2000 ETF",
    "GLD":     "SPDR Gold Shares",
    "TLT":     "iShares 20+ Year Treasury Bond ETF",
    # US large-cap tech
    "MSFT":    "Microsoft",
    "AAPL":    "Apple",
    "GOOGL":   "Alphabet",
    "AMZN":    "Amazon",
    "NVDA":    "NVIDIA",
}


def get_available_assets() -> dict[str, str]:
    """Return the full asset universe mapping ticker → name."""
    return ASSET_UNIVERSE


@st.cache_data(ttl=3600, show_spinner=False)
def load_price_data(
    tickers: list[str],
    start_date: str,
    end_date: str,
) -> pd.DataFrame | None:
    """
    Download adjusted close prices for a list of tickers.

    Parameters
    ----------
    tickers    : List of Yahoo Finance ticker symbols.
    start_date : 'YYYY-MM-DD' start of date range.
    end_date   : 'YYYY-MM-DD' end of date range.

    Returns
    -------
    DataFrame with DatetimeIndex and one column per ticker, or None on failure.
    """
    try:
        raw = yf.download(
            tickers=tickers,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
        )

        if isinstance(raw.columns, pd.MultiIndex):
            prices = raw["Close"].copy()
        else:
            prices = raw[["Close"]].copy()
            prices.columns = tickers

        # Drop columns that are entirely NaN (ticker failed to download)
        prices = prices.dropna(axis=1, how="all")

        # Forward-fill then back-fill small gaps (weekends / holidays)
        prices = prices.ffill().bfill()

        # Need at least 60 trading days for meaningful risk metrics
        if len(prices) < 60:
            return None

        return prices

    except Exception as exc:
        st.error(f"Data download error: {exc}")
        return None
