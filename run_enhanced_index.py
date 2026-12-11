import os
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.metrics import roc_auc_score
from src.utils.config import PROCESSED_DIR, TABLES_DIR
from src.metrics.indicators import expanding_zscore
from run_validation import load_series, stress_label, STRESS_PERIODS

MIN_TRAIN = 52
REFIT_EVERY = 5
GRAPH_THRESHOLD = 0.4


def load_corr_matrices():
    obj = pd.read_pickle(os.path.join(PROCESSED_DIR, "rolling_corr.pkl"))
    if isinstance(obj, dict):
        return {pd.Timestamp(k): v for k, v in obj.items()}
    return {pd.Timestamp(k): v for k, v in obj}


def centrality_features(corr):
    c = corr.values.copy()
    np.fill_diagonal(c, 1.0)
    vals, vecs = np.linalg.eigh(c)
    v = np.abs(vecs[:, -1])
    v = v / np.linalg.norm(v)
    ipr = float(np.sum(v ** 4))
    adj = (np.abs(c) >= GRAPH_THRESHOLD).astype(int)
    np.fill_diagonal(adj, 0)
    deg = adj.sum(axis=1)
    n = len(deg)
    deg_central = float((deg.max() - deg).sum() / ((n - 1) * (n - 2))) if n > 2 else np.nan
    return {"eig_ipr": ipr, "degree_centralisation": deg_central}


def isolation_index(features):
    X = features.values
    raw = np.full(len(X), np.nan)
    model = None
    for t in range(MIN_TRAIN, len(X)):
        if model is None or (t - MIN_TRAIN) % REFIT_EVERY == 0:
            model = IsolationForest(n_estimators=200, random_state=42).fit(X[:t])
        raw[t] = -model.score_samples(X[t:t + 1])[0]
    return pd.Series(raw, index=features.index)


def main():
    ind = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
    mats = load_corr_matrices()
    cent = pd.DataFrame({d: centrality_features(m) for d, m in mats.items()}).T.sort_index()
    ind = ind.join(cent, how="left")
    for col in ["eig_ipr", "degree_centralisation"]:
        ind[f"z_{col}"] = expanding_zscore(ind[col])

    zcols = [c for c in ind.columns if c.startswith("z_")]
    feats = ind[zcols].dropna()
    ind["ml_raw"] = isolation_index(feats).reindex(ind.index)
    ind["ml_directional"] = ind["ml_raw"] * (ind["fragility_index"] > 0)
    ind.to_csv(os.path.join(TABLES_DIR, "indicators_enhanced.csv"))
    print(f"Features used by the Isolation Forest: {zcols}\n")

    base = load_series()
    df = base.join(ind[["eig_ipr", "degree_centralisation", "ml_raw", "ml_directional"]], how="inner").dropna()
    y = stress_label(df.index, STRESS_PERIODS)
    print(f"Windows with all measures: {len(df)}, in stress: {int(y.sum())}\n")

    print("Detection AUC:")
    for c in ["composite", "ml_directional", "ml_raw", "eig_ipr", "degree_centralisation", "avg_corr", "vix_z"]:
        if c in df.columns:
            print(f"  {c:24s} {roc_auc_score(y, df[c]):.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    print("\nCombination test (logistic regression, 5-fold CV):")
    for name, cols in {"VIX only": ["vix_z"],
                       "VIX + composite": ["vix_z", "composite"],
                       "VIX + ML index": ["vix_z", "ml_directional"],
                       "VIX + composite + centrality": ["vix_z", "composite", "eig_ipr", "degree_centralisation"]}.items():
        prob = cross_val_predict(LogisticRegression(max_iter=1000), df[cols], y, cv=cv, method="predict_proba")[:, 1]
        print(f"  {name:30s} AUC = {roc_auc_score(y, prob):.3f}")
    print(f"\nCorrelation(composite, vix_z) = {df['composite'].corr(df['vix_z']):.2f}")
    print(f"Correlation(ml_directional, vix_z) = {df['ml_directional'].corr(df['vix_z']):.2f}")


if __name__ == "__main__":
    main()