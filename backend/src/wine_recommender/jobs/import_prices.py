"""Load observed retail prices from a CSV you collected.

    python -m wine_recommender.jobs.import_prices prices.csv --dry-run
    python -m wine_recommender.jobs.import_prices prices.csv

Columns: wine_id, price, currency, retailer, observed_at (YYYY-MM-DD), bottle_ml,
source_url; optional: vintage, source_name. All or nothing: if any row is incomplete
or invalid, every problem is listed and nothing is loaded.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

from wine_recommender.config import DATA_DIR
from wine_recommender.pricing import store


def load(conn, path: Path, dry_run: bool = False, today=None) -> tuple[int, int]:
    """-> (new prices, already recorded). Raises ValueError listing every bad row."""
    errors, new, known = [], 0, 0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for line, r in enumerate(csv.DictReader(f), 2):
            get = lambda k: (r.get(k) or "").strip() or None
            try:
                _, created = store.record_retail_price(
                    conn, int(get("wine_id") or 0), float(get("price") or 0), get("currency"), get("retailer"),
                    get("observed_at"), int(get("bottle_ml") or 0), get("source_url"),
                    int(get("vintage")) if get("vintage") else None, get("source_name"), today)
                new, known = new + created, known + (not created)
            except ValueError as e:
                errors.append(f"line {line}: {e}")
    if errors or dry_run:
        conn.rollback()
    else:
        conn.commit()
    if errors:
        raise ValueError("\n".join(errors))
    return new, known


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("csv", type=Path)
    p.add_argument("--db", type=Path, default=DATA_DIR / "wines.db")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    for f in (args.csv, args.db):
        if not f.exists():
            p.error(f"file not found: {f}")
    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        new, known = load(conn, args.csv, args.dry_run)
    except (ValueError, RuntimeError) as e:
        print(f"Nothing loaded:\n{e}", file=sys.stderr)
        return 1
    finally:
        conn.close()
    print(f"{new} new prices, {known} already recorded" + (" (dry run: nothing written)" if args.dry_run else
          ". Rebuild the profiles: python -m wine_recommender.jobs.review_analytics"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
