"""Figure 4.1: fragility indicators over time, with stress periods shaded."""
import os

import matplotlib
import matplotlib.pyplot as plt

from src.utils.config import FIGURES_DIR
from src.visualization.network_plots import shade_stress

PANELS = [
    ("lambda_share", "Largest eigenvalue / N"),
    ("absorption", "Absorption ratio"),
    ("between_sector", "Between-sector corr."),
    ("mst_length", "MST mean length"),
    ("fragility_index", "Fragility index (z)"),
]


def plot_indicators(table, market=None, filename="fig_4_1_indicators.png", show=True):
    panels = [p for p in PANELS if p[0] in table.columns]
    rows = len(panels) + (1 if market is not None else 0)
    fig, axes = plt.subplots(rows, 1, figsize=(11, 2.1 * rows), sharex=True)

    for ax, (col, label) in zip(axes, panels):
        ax.plot(table.index, table[col], linewidth=1)
        ax.set_ylabel(label, fontsize=8)
        if col == "fragility_index":
            ax.axhline(0, color="black", linewidth=0.5)
        shade_stress(ax, label=(ax is axes[0]))

    if market is not None:
        ax = axes[-1]
        ax.plot(market.index, market["NIFTY50"], color="black", linewidth=1)
        ax.set_ylabel("NIFTY 50", fontsize=8)
        shade_stress(ax, label=False)

    axes[0].set_title("Structural fragility indicators (60-day windows)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, filename), dpi=200)
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig