# make_extra_figures.py — ROC curves, component heatmap, MST calm vs stress
import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from validate_objective import load_series, REFERENCE_DIR, TABLES_DIR

FIG = "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 10, "font.family": "serif"})

# ---------- 1. ROC curves on objective episodes ----------
df = load_series()
eps = pd.read_csv(os.path.join(REFERENCE_DIR, "stress_episodes_objective.csv"),
                  parse_dates=["peak_date", "end_date"])
y = pd.Series(0, index=df.index)
for r in eps.itertuples():
    y[(df.index >= r.peak_date) & (df.index <= r.end_date)] = 1
fig, ax = plt.subplots(figsize=(4.6, 4.2))
for col, name, ls in [("composite", "NCI", "-"), ("vix_z", "India VIX (z)", "--"),
                      ("avg_corr", "Average correlation", ":")]:
    if col in df:
        d = df[[col]].join(y.rename("y")).dropna()
        fpr, tpr, _ = roc_curve(d["y"], d[col])
        ax.plot(fpr, tpr, ls, lw=1.8, label=f"{name} (AUC {roc_auc_score(d['y'], d[col]):.3f})")
ax.plot([0, 1], [0, 1], color="grey", lw=0.8)
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
ax.legend(loc="lower right", frameon=False); ax.set_aspect("equal")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_roc_objective.png"),bbox_inches="tight", dpi=300); plt.close(fig)

# ---------- 2. Component correlation heatmap ----------
ind = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
comp = {"z_lambda_share": "Eigenvalue share", "z_absorption": "Absorption ratio",
        "z_avg_corr": "Avg. correlation", "z_between_sector": "Between-sector corr.",
        "z_mst_length": "MST length (negated)"}
C = ind[list(comp)].dropna().rename(columns=comp).corr()
fig, ax = plt.subplots(figsize=(5.2, 4.4))
im = ax.imshow(C.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(5)); ax.set_xticklabels(C.columns, rotation=40, ha="right")
ax.set_yticks(range(5)); ax.set_yticklabels(C.columns)
for i in range(5):
    for j in range(5):
        ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(C.values[i, j]) > 0.6 else "black")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_component_corr.png"),bbox_inches="tight", dpi=300); plt.close(fig)

# ---------- 3. MST in a calm window vs the COVID crash ----------
prices = pd.read_csv(os.path.join("data", "raw", "prices.csv"), index_col=0, parse_dates=True)
rets = np.log(prices).diff().dropna(how="all")

def mst_for(end):
    w = rets.loc[:end].tail(60).dropna(axis=1)
    rho = w.corr()
    D = np.sqrt(2 * (1 - rho.clip(-1, 1)))
    G = nx.Graph()
    for i, a in enumerate(D.index):
        for b in D.index[i + 1:]:
            G.add_edge(a, b, weight=D.loc[a, b])
    T = nx.minimum_spanning_tree(G)
    return T, np.mean([d["weight"] for _, _, d in T.edges(data=True)]), rho.values[np.triu_indices(len(rho), 1)].mean()

fig, axes = plt.subplots(1, 2, figsize=(9, 4.4))
for ax, (end, title) in zip(axes, [("2019-12-31", "Calm: window ending 31 Dec 2019"),
                                   ("2020-03-23", "Stress: window ending 23 Mar 2020")]):
    T, L, rbar = mst_for(end)
    pos = nx.kamada_kawai_layout(T)
    nx.draw_networkx_edges(T, pos, ax=ax, width=1.2, edge_color="#555555")
    nx.draw_networkx_nodes(T, pos, ax=ax, node_size=60, node_color="#1f5fa8")
    ax.set_title(f"{title}\nmean MST length {L:.2f}, mean correlation {rbar:.2f}", fontsize=9.5)
    ax.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_mst_calm_vs_stress.png"),bbox_inches="tight", dpi=300); plt.close(fig)

print("Saved: fig_roc_objective.png, fig_component_corr.png, fig_mst_calm_vs_stress.png")