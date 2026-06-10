"""Download an SPX ATM skew term structure into DuckDB (synthetic fallback).

Usage:
    python scripts/download_data.py --ticker ^SPX --db data/rbergomi.duckdb
"""

from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path

import pandas as pd

from rough_bergomi.data.fetchers import fetch_spx_skew
from rough_bergomi.data.store import init_db, upsert_skews


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ticker", default="^SPX")
    ap.add_argument("--db", default="data/rbergomi.duckdb")
    ap.add_argument("--max-expiries", type=int, default=8)
    args = ap.parse_args()

    print(f"Fetching ATM skew term structure for {args.ticker} …")
    df = fetch_spx_skew(args.ticker, max_expiries=args.max_expiries)
    df = df.assign(underlying=args.ticker, obs_date=date.today())
    df = df[["underlying", "obs_date", "maturity", "atm_skew"]]

    Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    con = init_db(args.db)
    n = upsert_skews(con, df)
    con.close()
    print(f"Stored {n} skew points to {args.db}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
