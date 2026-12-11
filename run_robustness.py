"""Step 3b: noise filtering, sector network and absorption-ratio shift.
Run from the project root:  py -m run_robustness
"""
import os

import pandas as pd

from src.graph_engine.filtering import filter_all
from src.graph_engine.rolling import compute_rolling_correlations, load_matrices, load_returns
from src.ingestion.universe import load_universe
from src.metrics.indicators import add_ar_shift, build_indicator_table
from src.utils.config import TABLES_DIR, WINDOW

if __name__ == "__main__":
    universe = load_universe()
    sectors = dict(zip(universe["ticker"], universe["industry"]))

    # 1. Main universe, with the absorption-ratio shift added
    main = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
    main = add_ar_shift(main)
    main.to_csv(os.path.join(TABLES_DIR, "indicators.csv"))

    # 2. RMT-filtered correlations
    filtered, n_signal = filter_all(load_matrices("rolling_corr.pkl"), WINDOW)
    filt = build_indicator_table(filtered, sectors, "indicators_rmt.csv")

    # 3. Sector-level network (9 sector indices)
    sector_returns = load_returns("sector_returns.csv")
    sector_mats = compute_rolling_correlations(sector_returns, min_nodes=5)
    sect = build_indicator_table(sector_mats, None, "indicators_sector.csv")

    # 4. Balanced panel (already built by run_indicators)
    bal = pd.read_csv(os.path.join(TABLES_DIR, "indicators_balanced.csv"), index_col=0, parse_dates=True)

    versions = {"main": main, "rmt_filtered": filt, "balanced_43": bal, "sector_9": sect}
    combined = pd.DataFrame({k: v["fragility_index"] for k, v in versions.items()}).dropna()

    print(f"Signal eigenvalues per window (RMT): median {int(n_signal.median())}, "
          f"max {int(n_signal.max())} on {n_signal.idxmax().date()}")
    print("\nCorrelation of the fragility index across versions:")
    print(combined.corr().round(2).to_string())
    print("\nPeak window of each version:")
    for k, v in versions.items():
        s = v["fragility_index"].dropna()
        print(f"  {k:13s} {s.idxmax().date()}  (z = {s.max():.2f})")
    print("\nAbsorption-ratio shift: top 5 windows")
    print(main["ar_shift"].nlargest(5).round(2).to_string())

    combined.corr().round(3).to_csv(os.path.join(TABLES_DIR, "table_robustness_versions.csv"))
    n_signal.to_csv(os.path.join(TABLES_DIR, "rmt_signal_eigenvalues.csv"))
    print("\nSaved: tables/indicators_rmt.csv, indicators_sector.csv, table_robustness_versions.csv")