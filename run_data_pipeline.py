"""Step 1: download data, build returns, run quality checks.
Run from the project root:  python run_data_pipeline.py
"""
from src.ingestion.data_collection import download_market_data
from src.preprocessing.quality import run_quality_checks
from src.preprocessing.returns import create_returns

if __name__ == "__main__":
    download_market_data()
    create_returns()
    run_quality_checks(show=False)
    print("\nAll done. Check data/raw/download_log.csv, tables/ and figures/.")