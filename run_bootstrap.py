# run_bootstrap.py — block-bootstrap CIs, paired NCI-vs-VIX test, leave-one-episode-out
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from validate_objective import load_series, REFERENCE_DIR, TABLES_DIR

N_BOOT = 2000
BLOCK = 26          # windows per block (~6 months); exceeds the 12-window overlap of 60-day windows
COLS = {"composite": "NCI", "vix_z": "India VIX (z)", "avg_corr": "Average correlation"}


def labels(index, eps):
    y = pd.Series(0, index=index)
    for r in eps.itertuples():
        y[(index >= r.peak_date) & (index <= r.end_date)] = 1
    return y


def block_indices(n, block, rng):
    starts = rng.integers(0, n - block + 1, size=int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def main():
    df = load_series()
    eps = pd.read_csv(os.path.join(REFERENCE_DIR, "stress_episodes_objective.csv"),
                      parse_dates=["peak_date", "end_date"])
    cols = [c for c in COLS if c in df]
    df = df[cols].dropna()
    y = labels(df.index, eps).values
    X = df.values
    real = {c: roc_auc_score(y, df[c]) for c in cols}

    rng = np.random.default_rng(42)
    boot = {c: [] for c in cols}
    diff = []
    for _ in range(N_BOOT):
        idx = block_indices(len(y), BLOCK, rng)
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        a = {c: roc_auc_score(yy, X[idx, i]) for i, c in enumerate(cols)}
        for c in cols:
            boot[c].append(a[c])
        if "vix_z" in a:
            diff.append(a["composite"] - a["vix_z"])

    rows = []
    for c in cols:
        lo, hi = np.percentile(boot[c], [2.5, 97.5])
        rows.append({"measure": COLS[c], "auc": round(real[c], 3),
                     "ci_low": round(lo, 3), "ci_high": round(hi, 3)})
    res = pd.DataFrame(rows)
    print(f"Block bootstrap ({len(boot['composite'])} resamples, block = {BLOCK} windows)\n{res}\n")

    if diff:
        d = np.array(diff)
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = (np.sum(d <= 0) + 1) / (len(d) + 1)
        print(f"Paired NCI - VIX: diff = {real['composite'] - real['vix_z']:.3f}, "
              f"95% CI [{lo:.3f}, {hi:.3f}], one-sided p = {p:.3f}\n")

    # leave-one-episode-out: drop each episode's windows and recompute
    loo = []
    for r in eps.itertuples():
        keep = ~((df.index >= r.peak_date) & (df.index <= r.end_date))
        yk = y[keep]
        if yk.sum() == 0:
            continue
        loo.append({"dropped": r.episode_id,
                    **{COLS[c]: round(roc_auc_score(yk, df.loc[keep, c]), 3) for c in cols}})
    loo = pd.DataFrame(loo)
    print("Leave-one-episode-out AUC range:")
    for c in cols:
        print(f"  {COLS[c]}: {loo[COLS[c]].min():.3f} – {loo[COLS[c]].max():.3f}")

    res.to_csv(os.path.join(TABLES_DIR, "table_auc_bootstrap.csv"), index=False)
    loo.to_csv(os.path.join(TABLES_DIR, "table_auc_leave_one_episode.csv"), index=False)


if __name__ == "__main__":
    main()