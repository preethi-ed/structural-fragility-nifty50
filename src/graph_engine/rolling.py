"""Rolling-window correlation matrices.

Every STEP trading days, take the previous WINDOW days of returns and compute the
correlation matrix of stocks with enough data in that window (MIN_COVERAGE).
Each matrix is labelled by the LAST date of its window, so it only uses
information available on that date (no look-ahead).
"""
import os
import pickle

import numpy as np
import pandas as pd

from src.utils.config import MIN_COVERAGE, PROCESSED_DIR, STEP, WINDOW, ensure_dirs


def load_returns(name="returns.csv"):
    return pd.read_csv(os.path.join(PROCESSED_DIR, name), index_col=0, parse_dates=True)


def window_end_positions(n_days, window=WINDOW, step=STEP):
    """Row positions of the last day of each window."""
    return list(range(window - 1, n_days, step))


def window_correlation(returns_window, min_coverage=MIN_COVERAGE):
    """Correlation matrix of stocks with enough data in this window."""
    coverage = returns_window.notna().mean()
    eligible = coverage[coverage >= min_coverage].index
    sub = returns_window[eligible]

    min_periods = int(np.ceil(min_coverage * len(returns_window)))
    corr = sub.corr(min_periods=min_periods)

    ok = corr.notna().all(axis=1)          # drop stocks whose correlations failed
    return corr.loc[ok, ok]


def compute_rolling_correlations(returns=None, window=WINDOW, step=STEP,
                                 min_coverage=MIN_COVERAGE, tickers=None,min_nodes=10):
    """Return {window_end_date: correlation matrix}. `tickers` restricts the universe."""
    returns = load_returns() if returns is None else returns
    if tickers is not None:
        returns = returns[[t for t in tickers if t in returns.columns]]

    matrices = {}
    for end in window_end_positions(len(returns), window, step):
        block = returns.iloc[end - window + 1:end + 1]
        corr = window_correlation(block, min_coverage)
        if corr.shape[0] >= min_nodes:              # need a meaningful network
            matrices[returns.index[end]] = corr
    return matrices


def average_correlation(corr):
    """Mean of the off-diagonal correlations."""
    values = corr.values
    n = values.shape[0]
    return (values.sum() - n) / (n * (n - 1))


def summarise_windows(matrices):
    rows = [{"date": date, "n_stocks": c.shape[0], "avg_corr": average_correlation(c)}
            for date, c in matrices.items()]
    return pd.DataFrame(rows).set_index("date")


def balanced_panel(returns, min_coverage=MIN_COVERAGE):
    """Stocks with data on at least `min_coverage` of ALL days (robustness universe)."""
    coverage = returns.notna().mean()
    return coverage[coverage >= min_coverage].index.tolist()


def save_matrices(matrices, name):
    with open(os.path.join(PROCESSED_DIR, name), "wb") as f:
        pickle.dump(matrices, f)


def load_matrices(name="rolling_corr.pkl"):
    with open(os.path.join(PROCESSED_DIR, name), "rb") as f:
        return pickle.load(f)


def build_all_rolling_correlations():
    """Main universe + balanced panel; saves matrices and summaries."""
    ensure_dirs()
    returns = load_returns()

    main = compute_rolling_correlations(returns)
    save_matrices(main, "rolling_corr.pkl")
    summary = summarise_windows(main)
    summary.to_csv(os.path.join(PROCESSED_DIR, "window_summary.csv"))

    panel_tickers = balanced_panel(returns)
    panel = compute_rolling_correlations(returns, tickers=panel_tickers)
    save_matrices(panel, "rolling_corr_balanced.pkl")
    summarise_windows(panel).to_csv(os.path.join(PROCESSED_DIR, "window_summary_balanced.csv"))

    print(f"Windows: {len(main)}  ({summary.index.min().date()} to {summary.index.max().date()})")
    print(f"Stocks per window: min {summary['n_stocks'].min()}, max {summary['n_stocks'].max()}")
    print(f"Balanced panel: {len(panel_tickers)} stocks, {len(panel)} windows")
    return main, panel, summary