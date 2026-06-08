#!/usr/bin/env python
"""CLI to (re)generate the committed synthetic sample (FR-20).

Usage:
    python scripts/generate_data.py [--seed 42] [--out data/sales.csv]

The output is reproducible for a given seed and lets the app run offline
immediately after ``git clone`` (NFR-2).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly without installation.
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from price_optimize import config  # noqa: E402
from price_optimize.data_gen import write_sales  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic sales data.")
    parser.add_argument("--seed", type=int, default=config.SEED, help="RNG seed (FR-20).")
    parser.add_argument("--out", type=Path, default=config.SALES_CSV, help="Output CSV path.")
    args = parser.parse_args()

    df = write_sales(path=args.out, seed=args.seed)
    print(f"Wrote {len(df):,} rows x {df.shape[1]} cols to {args.out}")
    print(f"SKUs: {sorted(df['sku'].unique())}")
    print(f"Date range: {df['date'].min().date()} .. {df['date'].max().date()}")


if __name__ == "__main__":
    main()
