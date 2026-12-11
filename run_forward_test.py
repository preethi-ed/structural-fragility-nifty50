import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.utils.config import RAW_DIR
from run_validation import load_series

MIN_TRAIN = 52
HORIZON_DAYS = 20
SPIKE_Z = 1.5
SPIKE_WINDOWS = 4


def excess_coupling(df):
    resid = pd.Series(np.nan, index=df.index)
    for t in range(MIN_TRAIN, len(df)):
        past = df.iloc[:t]
        b, a = np.polyfit(past["vix_z"], past["composite"], 1)
        resid.iloc[t] = df["composite"].iloc[t] - (a + b * df["vix_z"].iloc[t])
    return resid


def forward_realised_vol(index):
    px = pd.read_csv(os.path.join(RAW_DIR, "market.csv"), index_col=0, parse_dates=True)["NIFTY50"]
    r = np.log(px).diff()
    fwd = r[::-1].rolling(HORIZON_DAYS).std()[::-1].shift(-1) * np.sqrt(252)
    return fwd.reindex(index, method="ffill")


def partial_corr(x, y, z):
    rx = x - np.polyval(np.polyfit(z, x, 1), z)
    ry = y - np.polyval(np.polyfit(z, y, 1), z)
    return np.corrcoef(rx, ry)[0, 1]


def main():
    df = load_series()
    df["excess"] = excess_coupling(df)
    df["fwd_vol"] = forward_realised_vol(df.index)
    df["future_spike"] = (df["vix_z"].rolling(SPIKE_WINDOWS).max().shift(-SPIKE_WINDOWS) > SPIKE_Z).astype(float)
    df.loc[df["vix_z"].shift(-SPIKE_WINDOWS).isna(), "future_spike"] = np.nan
    d = df.dropna()
    print(f"Windows used: {len(d)}\n")

    print("A. Does structure predict next-20-day realised volatility beyond today's VIX?")
    print(f"   corr(vix_z, fwd_vol)                 = {d['vix_z'].corr(d['fwd_vol']):.3f}")
    print(f"   corr(composite, fwd_vol)             = {d['composite'].corr(d['fwd_vol']):.3f}")
    print(f"   partial corr(composite, fwd_vol | VIX) = {partial_corr(d['composite'], d['fwd_vol'], d['vix_z']):.3f}")
    print(f"   corr(excess coupling, fwd_vol)       = {d['excess'].corr(d['fwd_vol']):.3f}")

    calm = d[d["vix_z"] < 0]
    print(f"\nB. Hidden fragility: in calm markets (VIX below average, n={len(calm)}),")
    print(f"   does excess coupling predict a VIX spike (z > {SPIKE_Z}) within ~{SPIKE_WINDOWS * 5} trading days?")
    if calm["future_spike"].nunique() == 2:
        print(f"   spikes ahead: {int(calm['future_spike'].sum())}")
        print(f"   AUC(excess coupling) = {roc_auc_score(calm['future_spike'], calm['excess']):.3f}")
        print(f"   AUC(composite)       = {roc_auc_score(calm['future_spike'], calm['composite']):.3f}")
        print(f"   AUC(vix_z)           = {roc_auc_score(calm['future_spike'], calm['vix_z']):.3f}")
    else:
        print("   Not enough spikes after calm windows to test.")


if __name__ == "__main__":
    main()