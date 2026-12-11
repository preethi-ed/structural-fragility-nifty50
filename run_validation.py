import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.utils.config import PROCESSED_DIR, RAW_DIR, TABLES_DIR, ensure_dirs
from src.visualization.network_plots import STRESS_PERIODS
from src.metrics.indicators import expanding_zscore

COMPOSITE_COL = "fragility_index"
THRESHOLD = 2.0
LOOKBACK_DAYS = 60
N_PLACEBO = 1000
SPLIT_DATE = "2021-01-01"


def load_series():
    ind = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
    if COMPOSITE_COL not in ind.columns:
        raise KeyError(f"'{COMPOSITE_COL}' not found. Columns: {list(ind.columns)}")
    market = pd.read_csv(os.path.join(RAW_DIR, "market.csv"), index_col=0, parse_dates=True)
    vix = market["INDIAVIX"].reindex(ind.index, method="ffill")
    vix_z = expanding_zscore(vix)
    df = pd.DataFrame({"composite": ind[COMPOSITE_COL], "vix_level": vix, "vix_z": vix_z})
    if "avg_corr" in ind.columns:
        df["avg_corr"] = ind["avg_corr"]
    return df.dropna()


def stress_label(index, periods):
    y = pd.Series(0, index=index)
    for start, end in periods.values():
        y[(index >= pd.Timestamp(start)) & (index <= pd.Timestamp(end))] = 1
    return y


def auc_table(df, y, cols):
    return {c: round(roc_auc_score(y, df[c]), 3) for c in cols}


def lead_times(df, cols):
    rows = []
    for name, (start, end) in STRESS_PERIODS.items():
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        row = {"period": name, "start": start}
        for c in ["composite", "vix_z"]:
            window = df.loc[s - pd.Timedelta(days=LOOKBACK_DAYS): e, c]
            hit = window[window > THRESHOLD]
            row[f"{c}_lead_days"] = (hit.index[0] - s).days if len(hit) else None
            row[f"{c}_peak"] = round(window.max(), 2) if len(window) else None
        rows.append(row)
    return pd.DataFrame(rows)


def placebo(df, col, n=N_PLACEBO, seed=42):
    rng = np.random.default_rng(seed)
    lengths = [(pd.Timestamp(e) - pd.Timestamp(s)).days for s, e in STRESS_PERIODS.values()]
    lo, hi = df.index.min(), df.index.max()
    aucs = []
    for _ in range(n):
        fake = {}
        for i, L in enumerate(lengths):
            start = lo + pd.Timedelta(days=int(rng.integers(0, (hi - lo).days - L)))
            fake[i] = (start, start + pd.Timedelta(days=L))
        y = stress_label(df.index, fake)
        if 0 < y.sum() < len(y):
            aucs.append(roc_auc_score(y, df[col]))
    return np.array(aucs)


def main():
    ensure_dirs()
    df = load_series()
    y = stress_label(df.index, STRESS_PERIODS)
    cols = [c for c in ["composite", "vix_level", "vix_z", "avg_corr"] if c in df.columns]
    print(f"Windows: {len(df)}, in stress: {int(y.sum())}\n")

    print("1. Detection AUC (full sample):", auc_table(df, y, cols))

    early = df.index < SPLIT_DATE
    print("4. AUC before", SPLIT_DATE, ":", auc_table(df[early], y[early], cols))
    print("   AUC from  ", SPLIT_DATE, ":", auc_table(df[~early], y[~early], cols))

    lt = lead_times(df, cols)
    print(f"\n2. Lead time (days from period start to first z > {THRESHOLD}; negative = early):")
    print(lt.to_string(index=False))

    real = roc_auc_score(y, df["composite"])
    fake = placebo(df, "composite")
    p = (np.sum(fake >= real) + 1) / (len(fake) + 1)
    print(f"\n3. Placebo: real AUC {real:.3f} vs placebo mean {fake.mean():.3f} "
          f"(95th pct {np.percentile(fake, 95):.3f}), p = {p:.4f}")

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, feats in {"VIX only": ["vix_z"],
                        "Composite only": ["composite"],
                        "VIX + composite": ["vix_z", "composite"]}.items():
        prob = cross_val_predict(LogisticRegression(), df[feats], y, cv=cv,
                                 method="predict_proba")[:, 1]
        print(f"5. {name:16s} AUC = {roc_auc_score(y, prob):.3f}")
    print(f"   Correlation(composite, vix_z) = {df['composite'].corr(df['vix_z']):.2f}")

    pd.DataFrame([auc_table(df, y, cols)]).to_csv(os.path.join(TABLES_DIR, "table_validation_auc.csv"), index=False)
    lt.to_csv(os.path.join(TABLES_DIR, "table_lead_times.csv"), index=False)


if __name__ == "__main__":
    main()