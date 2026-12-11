# run_ablation.py — correlation of NCI components and leave-one-component-out AUC
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from validate_objective import REFERENCE_DIR, TABLES_DIR

COMP = {"z_lambda_share": 1, "z_absorption": 1, "z_avg_corr": 1,
        "z_between_sector": 1, "z_mst_length": -1}

df = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
missing = [c for c in COMP if c not in df]
if missing:
    raise SystemExit(f"Columns not found: {missing}. Available: {list(df.columns)}")
df = df[list(COMP)].dropna()
eps = pd.read_csv(os.path.join(REFERENCE_DIR, "stress_episodes_objective.csv"),
                  parse_dates=["peak_date", "end_date"])
y = pd.Series(0, index=df.index)
for r in eps.itertuples():
    y[(df.index >= r.peak_date) & (df.index <= r.end_date)] = 1

signed = df.mul(pd.Series(COMP))
print("Correlation between components (MST sign-flipped):")
print(signed.corr().round(2), "\n")

full = signed.mean(axis=1)
rows = [{"index": "All five (NCI)", "auc": roc_auc_score(y, full)}]
for c in COMP:
    rows.append({"index": f"Without {c}", "auc": roc_auc_score(y, signed.drop(columns=c).mean(axis=1))})
for c in COMP:
    rows.append({"index": f"{c} alone", "auc": roc_auc_score(y, signed[c])})
out = pd.DataFrame(rows).round(3)
print(out.to_string(index=False))
out.to_csv(os.path.join(TABLES_DIR, "table_ablation.csv"), index=False)