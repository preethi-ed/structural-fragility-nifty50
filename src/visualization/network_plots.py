"""Figures for the dynamic-network stage."""
import os

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import FIGURES_DIR

STRESS_PERIODS = {
    "China devaluation": ("2015-08-10", "2015-09-30"),
    "Global sell-off": ("2016-01-01", "2016-02-29"),
    "Demonetisation": ("2016-11-08", "2016-12-31"),
    "IL&FS": ("2018-09-01", "2018-10-31"),
    "COVID": ("2020-02-20", "2020-04-30"),
    "Rate shock / Ukraine": ("2022-02-15", "2022-06-30"),
    "Hindenburg": ("2023-01-24", "2023-02-28"),
    "Election result": ("2024-06-04", "2024-06-28"),
}


def shade_stress(ax, label=True):
    for name, (a, b) in STRESS_PERIODS.items():
        ax.axvspan(pd.Timestamp(a), pd.Timestamp(b), color="grey", alpha=0.2)
        if label:
            ax.text(pd.Timestamp(a), ax.get_ylim()[1], name, fontsize=7,
                    rotation=90, va="top", ha="right")


def plot_avg_correlation(summary, market=None, filename="fig_3_2_avg_correlation.png", show=True):
    """Average pairwise correlation per window, with NIFTY 50 underneath if given."""
    rows = 2 if market is not None else 1
    fig, axes = plt.subplots(rows, 1, figsize=(11, 3.2 * rows), sharex=True, squeeze=False)

    ax = axes[0, 0]
    ax.plot(summary.index, summary["avg_corr"], linewidth=1)
    ax.set_ylabel("Average correlation")
    ax.set_title("Average pairwise correlation (60-day windows, NIFTY 50 stocks)")
    shade_stress(ax)

    if market is not None:
        ax2 = axes[1, 0]
        ax2.plot(market.index, market["NIFTY50"], linewidth=1, color="black")
        ax2.set_ylabel("NIFTY 50")
        shade_stress(ax2, label=False)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=200)
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig