import os
import pandas as pd
from src.utils.config import RAW_DIR, REFERENCE_DIR, TABLES_DIR

DROP = -0.07
WINDOW = 20
MERGE_GAP = 20
NCI_COL = "fragility_index"


def detect():
    px = pd.read_csv(os.path.join(RAW_DIR, "market.csv"), index_col=0, parse_dates=True)["NIFTY50"].dropna()
    peak = px.rolling(WINDOW, min_periods=1).max()
    dd = px / peak - 1
    hit = dd <= DROP
    days = list(px.index)
    episodes, cur = [], None
    for i, d in enumerate(days):
        if hit.iloc[i]:
            if cur and i - cur["last_i"] <= MERGE_GAP:
                cur["last_i"], cur["end"] = i, d
                if dd.iloc[i] < cur["mdd"]:
                    cur["mdd"], cur["trough"] = dd.iloc[i], d
            else:
                if cur:
                    episodes.append(cur)
                lo = max(0, i - WINDOW + 1)
                start = px.iloc[lo:i + 1].idxmax()
                cur = {"peak_date": start, "trough": d, "end": d, "mdd": dd.iloc[i], "last_i": i}
    if cur:
        episodes.append(cur)
    return episodes


def main():
    ind = pd.read_csv(os.path.join(TABLES_DIR, "indicators.csv"), index_col=0, parse_dates=True)
    first_nci = ind[NCI_COL].first_valid_index()
    ev = pd.read_csv(os.path.join(REFERENCE_DIR, "events.csv"), parse_dates=["date"])
    rows = []
    for k, e in enumerate(detect(), start=1):
        rows.append({"episode_id": f"X{k:02d}", "peak_date": e["peak_date"].date(), "trough_date": e["trough"].date(),
                     "end_date": e["end"].date(), "max_drawdown": round(e["mdd"], 3),
                     "nci_available": e["peak_date"] >= first_nci, "cause_event_ids": "", "label": ""})
    out = pd.DataFrame(rows)
    path = os.path.join(REFERENCE_DIR, "stress_episodes_objective.csv")
    if os.path.exists(path):
        print(f"{path} already exists; not overwriting your labels. Delete it to regenerate.")
    else:
        out.to_csv(path, index=False)
        print(f"Saved {path}")
    print(f"\nEpisodes with NIFTY falling {abs(DROP):.0%}+ within {WINDOW} trading days "
          f"(NCI available from {first_nci.date()}):\n")
    for r in out.itertuples():
        print(f"{r.episode_id}  peak {r.peak_date}  trough {r.trough_date}  drawdown {r.max_drawdown:.1%}  "
              f"NCI available: {r.nci_available}")
        lo, hi = pd.Timestamp(r.peak_date) - pd.Timedelta(days=45), pd.Timestamp(r.trough_date)
        near = ev[(ev["date"] >= lo) & (ev["date"] <= hi)]
        for n in near.itertuples():
            print(f"      candidate: [{n.event_id}] {n.date.date()} {n.title}")
        if near.empty:
            print("      candidate: none in events.csv: add the cause")


if __name__ == "__main__":
    main()