"""Data-quality checks: coverage table (Table 3.1) and index/VIX plot (Figure 3.1)."""
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src.ingestion.universe import load_universe
from src.utils.config import FIGURES_DIR, RAW_DIR, START, TABLES_DIR, ensure_dirs

STRESS_PERIODS = {                       # shaded on the plot for a visual check only
    "COVID crash": ("2020-02-20", "2020-03-31"),
}


def coverage_table(prices, universe=None):
    """Per stock: first/last date and share of trading days with a price."""
    universe = universe if universe is not None else load_universe()
    trading_days = prices.index[prices.index >= pd.Timestamp(START)]

    rows = []
    for ticker in prices.columns:
        s = prices[ticker].reindex(trading_days)
        valid = s.dropna()
        first = valid.index.min() if len(valid) else None
        since_first = s.loc[first:] if first is not None else s.iloc[0:0]
        rows.append({
            "ticker": ticker,
            "first_date": first.date() if first is not None else None,
            "last_date": valid.index.max().date() if len(valid) else None,
            "n_obs": len(valid),
            "coverage_full_period_pct": 100 * len(valid) / len(trading_days),
            "coverage_since_listing_pct": 100 * since_first.notna().mean() if len(since_first) else 0.0,
        })

    table = pd.DataFrame(rows).merge(
        universe[["ticker", "company", "industry"]], on="ticker", how="left")
    cols = ["ticker", "company", "industry", "first_date", "last_date", "n_obs",
            "coverage_full_period_pct", "coverage_since_listing_pct"]
    return table[cols].sort_values("coverage_full_period_pct").reset_index(drop=True)


def plot_market(market, save=True, show=True):
    """Plot NIFTY 50 and India VIX with known stress periods shaded."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True)

    ax1.plot(market.index, market["NIFTY50"], linewidth=1)
    ax1.set_ylabel("NIFTY 50")
    ax2.plot(market.index, market["INDIAVIX"], linewidth=1, color="tab:red")
    ax2.set_ylabel("India VIX")

    for label, (a, b) in STRESS_PERIODS.items():
        for ax in (ax1, ax2):
            ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="grey", alpha=0.25)
        ax1.text(pd.Timestamp(a), ax1.get_ylim()[1] * 0.95, label, fontsize=8)

    ax1.set_title("NIFTY 50 and India VIX")
    fig.tight_layout()

    if save:
        fig.savefig(os.path.join(FIGURES_DIR, "fig_3_1_nifty_vix.png"), dpi=200)
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig


def run_quality_checks(show=True):
    """Build Table 3.1 and Figure 3.1 from the raw files."""
    ensure_dirs()
    prices = pd.read_csv(os.path.join(RAW_DIR, "prices.csv"), index_col=0, parse_dates=True)
    market = pd.read_csv(os.path.join(RAW_DIR, "market.csv"), index_col=0, parse_dates=True)

    table = coverage_table(prices)
    table.to_csv(os.path.join(TABLES_DIR, "table_3_1_coverage.csv"), index=False)

    low = table[table["coverage_full_period_pct"] < 95]
    print(f"Stocks with <95% coverage over the full period: {len(low)}")
    if len(low):
        print(low[["ticker", "company", "first_date", "coverage_full_period_pct"]]
              .round(1).to_string(index=False))

    plot_market(market, show=show)
    return table