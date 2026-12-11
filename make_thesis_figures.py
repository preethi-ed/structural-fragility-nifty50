import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.utils.config import TABLES_DIR, FIGURES_DIR, RAW_DIR
from src.visualization.network_plots import STRESS_PERIODS
from src.metrics.indicators import expanding_zscore

NCI_COL = "fragility_index"

TABLES = {
    "table_validation_auc.csv": ("tab_validation_auc", "Stress-detection AUC on curated stress periods."),
    "table_validation_auc_objective.csv": ("tab_validation_auc_objective",
                                           "Detection AUC under objective drawdown-based stress labels."),
    "table_lead_times.csv": ("tab_lead_times", "Days from stress-period start to first z > 2 (negative = early)."),
    "rag_retrieval_eval.csv": ("tab_rag_retrieval", "Retrieval rank of the true cause on curated stress periods."),
    "rag_retrieval_eval_objective.csv": ("tab_rag_retrieval_objective",
                                         "Retrieval rank of the true cause on objective episodes."),
    "rag_prior_sensitivity.csv": ("tab_rag_prior_sensitivity", "Sensitivity of retrieval to the prior weight."),
}


def fig_nci():
    ind = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
    vix = pd.read_csv(os.path.join(RAW_DIR, "market.csv"), index_col=0, parse_dates=True)["INDIAVIX"]
    vix_z = expanding_zscore(vix.reindex(ind.index, method="ffill"))
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for ax in axes:
        for s, e in STRESS_PERIODS.values():
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="#FAC775", alpha=0.35, lw=0)
    axes[0].plot(ind.index, ind[NCI_COL], color="#534AB7", lw=1.4)
    axes[0].axhline(2.0, color="#A32D2D", ls="--", lw=1, label="z = 2 threshold")
    axes[0].axhline(0, color="#888780", lw=0.6)
    axes[0].set_ylabel("NCI (z)")
    axes[0].set_title("Network Coupling Index of NIFTY 50 constituents (shaded: stress periods)")
    top = axes[0].get_ylim()[1]
    for name, (s, e) in STRESS_PERIODS.items():
        axes[0].text(pd.Timestamp(s), top * 0.95, name, fontsize=7, rotation=90, va="top", ha="right")
    first = ind[NCI_COL].first_valid_index()
    axes[0].axvspan(ind.index.min(), first, color="#D3D1C7", alpha=0.4, lw=0)
    axes[0].text(ind.index.min(), -1.8, "  warm-up\n  (52 windows)", fontsize=7, color="#5F5E5A")
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].plot(vix_z.index, vix_z, color="#0F6E56", lw=1.2)
    axes[1].axhline(2.0, color="#A32D2D", ls="--", lw=1)
    axes[1].set_ylabel("India VIX (z)")
    axes[1].set_xlabel("Window end date")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(FIGURES_DIR, "fig_5_1_nci_vs_vix.png")
    fig.savefig(path, dpi=300)
    print(f"Saved {path}")


def tables():
    for fname, (name, caption) in TABLES.items():
        path = os.path.join(TABLES_DIR, fname)
        if not os.path.exists(path):
            print(f"Skipped {fname} (not found)")
            continue
        df = pd.read_csv(path)
        tex = df.to_latex(index=False, float_format="%.3f", caption=caption, label=f"tab:{name}", escape=True)
        with open(os.path.join(TABLES_DIR, f"{name}.tex"), "w", encoding="utf-8") as f:
            f.write(tex)
        print(f"Saved tables/{name}.tex")


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig_nci()
    tables()