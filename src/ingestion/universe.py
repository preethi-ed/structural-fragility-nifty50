"""Load the official NIFTY 50 constituent list (niftyindices.com)."""
import pandas as pd

from src.utils.config import UNIVERSE_FILE


def load_universe(path=UNIVERSE_FILE):
    """Return a DataFrame with columns: symbol, ticker, company, industry.

    `ticker` is the Yahoo Finance symbol (NSE symbol + '.NS').
    """
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    required = {"Symbol", "Company Name", "Industry"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Constituents file is missing columns: {missing}")

    df = df.dropna(subset=["Symbol"])                      # drop blank/footer rows
    symbols = df["Symbol"].astype(str).str.strip()

    universe = pd.DataFrame({
        "symbol": symbols,
        "ticker": symbols + ".NS",
        "company": df["Company Name"].astype(str).str.strip(),
        "industry": df["Industry"].astype(str).str.strip(),
    })

    universe = universe.drop_duplicates("symbol").sort_values("symbol").reset_index(drop=True)
    return universe