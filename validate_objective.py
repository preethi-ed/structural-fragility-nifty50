import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.utils.config import REFERENCE_DIR, TABLES_DIR
from run_validation import load_series


def main():
    df = load_series()
    eps = pd.read_csv(os.path.join(REFERENCE_DIR, "stress_episodes_objective.csv"),
                      parse_dates=["peak_date", "end_date"])
    y = pd.Series(0, index=df.index)
    for r in eps.itertuples():
        y[(df.index >= r.peak_date) & (df.index <= r.end_date)] = 1
    print(f"Windows: {len(df)}, inside objective episodes: {int(y.sum())} ({len(eps)} episodes)\n")
    res = {c: round(roc_auc_score(y, df[c]), 3) for c in ["composite", "vix_z", "avg_corr"] if c in df}
    print("Detection AUC with objective (drawdown-based) stress labels:", res)

    rng = np.random.default_rng(42)
    real = roc_auc_score(y, df["composite"])
    lengths = [(r.end_date - r.peak_date).days for r in eps.itertuples()]
    lo, hi = df.index.min(), df.index.max()
    fake = []
    for _ in range(1000):
        yy = pd.Series(0, index=df.index)
        for L in lengths:
            s = lo + pd.Timedelta(days=int(rng.integers(0, max(1, (hi - lo).days - L))))
            yy[(df.index >= s) & (df.index <= s + pd.Timedelta(days=max(L, 7)))] = 1
        if 0 < yy.sum() < len(yy):
            fake.append(roc_auc_score(yy, df["composite"]))
    p = (np.sum(np.array(fake) >= real) + 1) / (len(fake) + 1)
    print(f"Placebo: real AUC {real:.3f} vs placebo mean {np.mean(fake):.3f}, p = {p:.4f}")
    pd.DataFrame([res]).to_csv(os.path.join(TABLES_DIR, "table_validation_auc_objective.csv"), index=False)


if __name__ == "__main__":
    main()