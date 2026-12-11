"""Step 3: fragility indicators + composite index.
Run from the project root:  py -m run_indicators
"""
import os

import pandas as pd

from src.graph_engine.rolling import load_matrices
from src.ingestion.universe import load_universe
from src.metrics.indicators import build_indicator_table
from src.utils.config import RAW_DIR
from src.visualization.indicator_plots import plot_indicators

if __name__ == "__main__":
    universe = load_universe()
    sectors = dict(zip(universe["ticker"], universe["industry"]))

    main = build_indicator_table(load_matrices("rolling_corr.pkl"), sectors, "indicators.csv")
    build_indicator_table(load_matrices("rolling_corr_balanced.pkl"), sectors, "indicators_balanced.csv")

    market = pd.read_csv(os.path.join(RAW_DIR, "market.csv"), index_col=0, parse_dates=True)
    plot_indicators(main, market, show=False)

    cols = ["n_stocks", "lambda_share", "absorption", "avg_corr", "between_sector",
            "within_sector", "mst_length", "fragility_index"]
    print("Summary across all windows:")
    print(main[cols].describe().round(3).to_string())
    print("\nTop 10 most fragile windows:")
    print(main["fragility_index"].nlargest(10).round(2).to_string())
    print("\nSaved: tables/indicators.csv, tables/indicators_balanced.csv, figures/fig_4_1_indicators.png")