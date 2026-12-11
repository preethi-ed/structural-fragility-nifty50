"""Central configuration for the thesis pipeline."""
import os

# ---------------------------------------------------------------- paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
REFERENCE_DIR = os.path.join(DATA_DIR, "reference")

FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
TABLES_DIR = os.path.join(PROJECT_ROOT, "tables")

UNIVERSE_FILE = os.path.join(REFERENCE_DIR, "ind_nifty50list.csv")
UNIVERSE_AS_OF = "2026-11-12"   # date the constituents file was downloaded

# ---------------------------------------------------------------- sample period
START = "2015-01-01"
END = "2026-11-01"              # yfinance treats END as exclusive

# ---------------------------------------------------------------- reference series (NOT network nodes)
INDEX_TICKER = "^NSEI"          # NIFTY 50 index: defines stress events
VIX_TICKER = "^INDIAVIX"        # India VIX: baseline to beat in validation

# Sector indices: only for the separate sector-level robustness network
SECTOR_TICKERS = {
    "Bank": "^NSEBANK",
    "IT": "^CNXIT",
    "Pharma": "^CNXPHARMA",
    "FMCG": "^CNXFMCG",
    "Auto": "^CNXAUTO",
    "Metal": "^CNXMETAL",
    "Energy": "^CNXENERGY",
    "Realty": "^CNXREALTY",
    "PSU Bank": "^CNXPSUBANK",
}

# ---------------------------------------------------------------- data quality
EXTREME_RETURN = 0.20           # flag any daily move above 20% for manual review

# ---------------------------------------------------------------- dynamic networks (Step 2 onwards)
WINDOW = 60                     # trading days per correlation window
STEP = 5                        # trading days between windows
MIN_COVERAGE = 0.95             # a stock needs data on 95% of days in a window
THRESHOLDS = [0.3, 0.4, 0.5, 0.6]

# Kept for last semester's notebook (build_graph.py imports it)
CORRELATION_THRESHOLD = 0.5


def ensure_dirs():
    """Create every output folder the pipeline writes to."""
    for path in (RAW_DIR, PROCESSED_DIR, REFERENCE_DIR, FIGURES_DIR, TABLES_DIR):
        os.makedirs(path, exist_ok=True)