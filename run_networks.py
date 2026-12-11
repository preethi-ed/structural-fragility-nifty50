"""Step 2: rolling-window correlation matrices and the first chart.
Run from the project root:  py -m run_networks
"""
import os

import pandas as pd

from src.graph_engine.build_graph import build_mst, build_threshold_graph
from src.graph_engine.rolling import build_all_rolling_correlations
from src.utils.config import RAW_DIR, THRESHOLDS
from src.visualization.network_plots import plot_avg_correlation

if __name__ == "__main__":
    main, panel, summary = build_all_rolling_correlations()

    market = pd.read_csv(os.path.join(RAW_DIR, "market.csv"), index_col=0, parse_dates=True)
    plot_avg_correlation(summary, market, show=False)

    last_date = max(main)
    corr = main[last_date]
    print(f"\nLatest window ending {last_date.date()}: {corr.shape[0]} stocks")
    for t in THRESHOLDS:
        G = build_threshold_graph(corr, t)
        print(f"  threshold {t}: {G.number_of_edges()} edges")
    T = build_mst(corr)
    print(f"  MST: {T.number_of_nodes()} nodes, {T.number_of_edges()} edges")
    print("\nSaved: data/processed/rolling_corr*.pkl, window_summary*.csv, figures/fig_3_2_avg_correlation.png")