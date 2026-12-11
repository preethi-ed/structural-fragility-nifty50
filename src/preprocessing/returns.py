"""Turn raw prices into daily log returns.

Missing values stay NaN on purpose: each rolling window later decides which
stocks have enough data (MIN_COVERAGE).
"""
import os

import numpy as np
import pandas as pd

from src.utils.config import EXTREME_RETURN, PROCESSED_DIR, RAW_DIR, TABLES_DIR, ensure_dirs
from src.utils.config import REFERENCE_DIR



def _read_prices(name):
    return pd.read_csv(os.path.join(RAW_DIR, name), index_col=0, parse_dates=True)


def log_returns(prices):
    """r_t = ln(P_t) - ln(P_{t-1}). Non-positive prices are treated as missing."""
    prices = prices.where(prices > 0)
    returns = np.log(prices).diff()
    return returns.iloc[1:]                              # only the first row is lost


def flag_extreme_returns(returns, threshold=EXTREME_RETURN):
    """List every daily move larger than `threshold` (in simple-return terms)."""
    stacked = returns.stack()
    extreme = stacked[(stacked > np.log(1 + threshold)) | (stacked < np.log(1 - threshold))]
    table = extreme.rename("log_return").reset_index()
    table.columns = ["date", "ticker", "log_return"]
    table["simple_return_pct"] = (np.exp(table["log_return"]) - 1) * 100
    return table.sort_values(["ticker", "date"]).reset_index(drop=True)


def apply_corporate_action_fixes(returns):
    """Set returns on known corporate-action dates to NaN (unadjusted by Yahoo)."""
    path = os.path.join(REFERENCE_DIR, "corporate_action_fixes.csv")
    if not os.path.exists(path):
        return returns, pd.DataFrame()
    fixes = pd.read_csv(path, parse_dates=["date"])
    returns = returns.copy()
    applied = []
    for _, row in fixes.iterrows():
        if row["ticker"] in returns.columns and row["date"] in returns.index:
            returns.loc[row["date"], row["ticker"]] = np.nan
            applied.append(row)
    print(f"Corporate-action fixes applied: {len(applied)}")
    return returns, pd.DataFrame(applied)


def create_returns():
    """Build and save stock, market and sector returns."""
    ensure_dirs()

    prices = _read_prices("prices.csv").dropna(axis=1, how="all")
    market = _read_prices("market.csv")
    sectors = _read_prices("sectors.csv").dropna(axis=1, how="all")

    returns = log_returns(prices)

    returns, fixes_applied = apply_corporate_action_fixes(returns)

    market_returns = pd.DataFrame(index=market.index)
    market_returns["NIFTY50_ret"] = np.log(market["NIFTY50"].where(market["NIFTY50"] > 0)).diff()
    market_returns["INDIAVIX"] = market["INDIAVIX"]      # VIX stays a level, not a return
    market_returns = market_returns.iloc[1:]

    sector_returns = log_returns(sectors)
    extreme = flag_extreme_returns(returns)
    ratio_flags = flag_ratio_moves(returns)
    ratio_flags.to_csv(os.path.join(TABLES_DIR, "suspected_corporate_actions.csv"), index=False)
    print(f"Suspected unadjusted corporate actions: {len(ratio_flags)}")

    returns.to_csv(os.path.join(PROCESSED_DIR, "returns.csv"))
    market_returns.to_csv(os.path.join(PROCESSED_DIR, "market_returns.csv"))
    sector_returns.to_csv(os.path.join(PROCESSED_DIR, "sector_returns.csv"))
    extreme.to_csv(os.path.join(TABLES_DIR, "extreme_returns.csv"), index=False)

    fixes_applied.to_csv(os.path.join(TABLES_DIR, "corporate_action_fixes_applied.csv"), index=False)

  

    print(f"Returns: {returns.shape[0]} days x {returns.shape[1]} stocks")
    print(f"Extreme moves (>{EXTREME_RETURN:.0%}) to review: {len(extreme)}")

    return {"returns": returns, "market_returns": market_returns,
            "sector_returns": sector_returns, "extreme": extreme}

COMMON_RATIOS = {"1:1 bonus / 1:2 split": 0.5, "1:2 bonus": 2/3, "1:3 bonus": 0.75,
                 "1:5 split": 0.2, "1:10 split": 0.1, "2:1 bonus": 1/3}

def flag_ratio_moves(returns, tol=0.01):
    """Flag one-day price ratios within 1% of a standard bonus/split ratio."""
    ratio = np.exp(returns.stack())
    rows = []
    for (date, ticker), r in ratio.items():
        for label, target in COMMON_RATIOS.items():
            if abs(r - target) <= tol:
                rows.append({"date": date, "ticker": ticker,
                             "price_ratio": round(r, 4), "likely_action": label})
    return pd.DataFrame(rows)