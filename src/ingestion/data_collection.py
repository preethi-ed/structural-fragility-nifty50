"""Download daily adjusted close prices from Yahoo Finance.

Outputs (in data/raw/):
    prices.csv        NIFTY 50 constituents, one column per ticker
    market.csv        NIFTY 50 index and India VIX
    sectors.csv       sector indices (robustness network only)
    download_log.csv  per-ticker status, first/last date, number of observations
"""
import os

import pandas as pd
import yfinance as yf

from src.ingestion.universe import load_universe
from src.utils.config import (END, INDEX_TICKER, RAW_DIR, SECTOR_TICKERS, START,VIX_TICKER, ensure_dirs)


def _download_close(tickers, start=START, end=END):
    """Download adjusted closes. Failed tickers come back as all-NaN columns."""
    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,      # adjusts for splits and dividends
        progress=False,
        threads=True,
        group_by="column",
    )

    if data is None or data.empty:
        return pd.DataFrame(columns=tickers, dtype=float)

    if isinstance(data.columns, pd.MultiIndex):
        close = data["Close"]
    else:                      # single ticker, flat columns
        close = data[["Close"]].rename(columns={"Close": tickers[0]})

    close = close.reindex(columns=tickers)
    close.index = pd.to_datetime(close.index)
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    return close.sort_index()


def _retry_failed(close, start=START, end=END):
    """Retry tickers that came back empty, one at a time."""
    failed = [t for t in close.columns if close[t].notna().sum() == 0]
    for ticker in failed:
        single = _download_close([ticker], start, end)
        if single[ticker].notna().sum() > 0:
            close[ticker] = single[ticker].reindex(close.index.union(single.index))
    return close.sort_index()


def _build_log(close, group, names=None):
    """Summarise what was downloaded for each ticker."""
    rows = []
    for ticker in close.columns:
        series = close[ticker].dropna()
        rows.append({
            "group": group,
            "ticker": ticker,
            "name": (names or {}).get(ticker, ""),
            "status": "ok" if len(series) else "FAILED",
            "first_date": series.index.min().date() if len(series) else None,
            "last_date": series.index.max().date() if len(series) else None,
            "n_obs": len(series),
        })
    return pd.DataFrame(rows)


def download_market_data():
    """Download stocks, index/VIX and sector indices; save everything to data/raw/."""
    ensure_dirs()
    universe = load_universe()
    stock_tickers = universe["ticker"].tolist()

    print(f"Downloading {len(stock_tickers)} NIFTY 50 stocks ...")
    prices = _retry_failed(_download_close(stock_tickers))
    prices = prices.dropna(how="all")                      # drop non-trading days

    print("Downloading NIFTY 50 index and India VIX ...")
    market = _retry_failed(_download_close([INDEX_TICKER, VIX_TICKER]))
    market = market.dropna(how="all").rename(columns={INDEX_TICKER: "NIFTY50", VIX_TICKER: "INDIAVIX"})

    print(f"Downloading {len(SECTOR_TICKERS)} sector indices ...")
    sector_names = {v: k for k, v in SECTOR_TICKERS.items()}
    sectors = _retry_failed(_download_close(list(SECTOR_TICKERS.values())))
    sectors = sectors.dropna(how="all")

    log = pd.concat([
        _build_log(prices, "stock", dict(zip(universe["ticker"], universe["company"]))),
        _build_log(market.rename(columns={"NIFTY50": INDEX_TICKER, "INDIAVIX": VIX_TICKER}),
                   "market", {INDEX_TICKER: "NIFTY 50", VIX_TICKER: "India VIX"}),
        _build_log(sectors, "sector", sector_names),
    ], ignore_index=True)

    sectors = sectors.rename(columns=sector_names)

    prices.to_csv(os.path.join(RAW_DIR, "prices.csv"))
    market.to_csv(os.path.join(RAW_DIR, "market.csv"))
    sectors.to_csv(os.path.join(RAW_DIR, "sectors.csv"))
    log.to_csv(os.path.join(RAW_DIR, "download_log.csv"), index=False)

    n_failed = (log["status"] == "FAILED").sum()
    print(f"Done: {prices.shape[0]} days x {prices.shape[1]} stocks. Failed tickers: {n_failed}")
    if n_failed:
        print(log.loc[log["status"] == "FAILED", ["group", "ticker", "name"]].to_string(index=False))

    return {"prices": prices, "market": market, "sectors": sectors, "log": log}