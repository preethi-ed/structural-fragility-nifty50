"""Structural fragility indicators, one row per rolling window.

Spectral
  lambda_share    largest eigenvalue / N        -> how much one market-wide factor dominates
  absorption      share of variance in top k eigenvalues (k = N/5, Kritzman et al. 2011)
Correlation
  avg_corr        mean pairwise correlation
  between_sector  mean correlation between stocks of DIFFERENT sectors
  within_sector   mean correlation between stocks of the SAME sector
Topology
  density_<t>     share of possible edges present at threshold t
  clustering_0.4  average clustering coefficient of the 0.4 threshold graph
  mst_length      mean edge distance of the minimum spanning tree (shorter = tighter market)

Composite index: each indicator is standardised with an EXPANDING mean and std
(past windows only), oriented so higher = more fragile, then averaged with equal
weights. No weights are fitted, and no future data is used.
"""
import os

import networkx as nx
import numpy as np
import pandas as pd

from src.graph_engine.build_graph import build_mst, build_threshold_graph
from src.utils.config import TABLES_DIR, THRESHOLDS, ensure_dirs

COMPOSITE_INPUTS = {           # indicator -> sign (+1: higher = more fragile)
    "lambda_share": +1,
    "absorption": +1,
    "avg_corr": +1,
    "between_sector": +1,
    "mst_length": -1,          # a shorter tree means a tighter, more fragile market
}
MIN_HISTORY = 52               # windows (~1 year) before the z-score is defined


def spectral_indicators(corr):
    eig = np.linalg.eigvalsh(corr.values)[::-1]          # real, sorted descending
    n = len(eig)
    k = max(1, int(np.ceil(n / 5)))
    return {
        "lambda_max": eig[0],
        "lambda_share": eig[0] / n,
        "absorption": eig[:k].sum() / eig.sum(),
    }


def correlation_indicators(corr, sectors=None):
    values = corr.values
    n = values.shape[0]
    mask = ~np.eye(n, dtype=bool)
    out = {"avg_corr": values[mask].mean()}

    if sectors is not None:
        labels = np.array([sectors.get(t, "Unknown") for t in corr.columns])
        same = labels[:, None] == labels[None, :]
        within = values[mask & same]
        between = values[mask & ~same]
        out["within_sector"] = within.mean() if within.size else np.nan
        out["between_sector"] = between.mean() if between.size else np.nan
    return out


def topology_indicators(corr, thresholds=THRESHOLDS):
    n = corr.shape[0]
    possible = n * (n - 1) / 2
    out = {}
    for t in thresholds:
        G = build_threshold_graph(corr, t)
        out[f"density_{t}"] = G.number_of_edges() / possible
        if t == 0.4:
            out["clustering_0.4"] = nx.average_clustering(G)
    T = build_mst(corr)
    out["mst_length"] = T.size(weight="weight") / (n - 1)
    return out


def window_indicators(corr, sectors=None):
    row = {"n_stocks": corr.shape[0]}
    row.update(spectral_indicators(corr))
    row.update(correlation_indicators(corr, sectors))
    row.update(topology_indicators(corr))
    return row


def compute_indicators(matrices, sectors=None):
    """One row per window, indexed by window end date."""
    rows = []
    for date in sorted(matrices):
        row = window_indicators(matrices[date], sectors)
        row["date"] = date
        rows.append(row)
    return pd.DataFrame(rows).set_index("date")


def expanding_zscore(series, min_history=MIN_HISTORY):
    """z_t = (x_t - mean of past values) / std of past values. Uses data up to t-1 only."""
    past = series.shift(1)
    mean = past.expanding(min_periods=min_history).mean()
    std = past.expanding(min_periods=min_history).std()
    return (series - mean) / std


def add_composite(indicators, inputs=COMPOSITE_INPUTS, min_history=MIN_HISTORY):
    df = indicators.copy()
    zcols = []
    for name, sign in inputs.items():
        if name in df.columns and df[name].notna().any():
            col = f"z_{name}"
            df[col] = sign * expanding_zscore(df[name], min_history)
            zcols.append(col)
    df["fragility_index"] = df[zcols].mean(axis=1, skipna=False)
    return df

def add_ar_shift(indicators, short=3, long=52):
    """Standardised absorption-ratio shift (Kritzman et al. 2011), in window units.

    (short-run mean AR - long-run mean AR) / long-run std AR.
    With a 5-day step, 3 windows ~ 15 trading days and 52 windows ~ 1 year.
    Uses past windows only.
    """
    df = indicators.copy()
    ar = df["absorption"]
    df["ar_shift"] = (ar.rolling(short).mean() - ar.rolling(long).mean()) / ar.rolling(long).std()
    return df


def build_indicator_table(matrices, sectors=None, name="indicators.csv"):
    ensure_dirs()
    table = add_composite(compute_indicators(matrices, sectors))
    table.to_csv(os.path.join(TABLES_DIR, name))
    return table