"""Rebuild the app's data bundle from the raw DataSF export.

Usage:
    python build_app_data.py                      # uses Spending_and_Revenue.csv(.gz) next to this file
    python build_app_data.py path/to/export.csv   # or any other location

Needs about 3 GB of free memory and one to three minutes.
"""
import sys
import time
from pathlib import Path

from app_data import BUNDLE_DIR, PROJECT_DIR, build_bundle
from data_utils import find_source_csv


def main() -> int:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else find_source_csv(PROJECT_DIR)
    if csv_path is None or not csv_path.exists():
        print("Spending_and_Revenue.csv (or .csv.gz) was not found. Download the CSV export from "
              "https://data.sf.gov/d/bpnb-jwfb and place it next to this script.")
        return 1
    started = time.time()
    meta = build_bundle(csv_path, BUNDLE_DIR)
    print(f"Done in {time.time() - started:,.0f} s. Source SHA-256: {meta['source_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
