"""Recover Wine Enthusiast prices the old importer overwrote.

    python -m wine_recommender.jobs.recover_prices --dry-run
    python -m wine_recommender.jobs.recover_prices

Before the price update, a second price for the same wine and vintage replaced the
first. This reads data/wines.csv again and APPENDS the prices that are missing, as
undated historical review prices. It cannot change anything else: each price goes to
the wine its review already belongs to (wine_sources), to a vintage that already
exists, and SQLite is told to refuse any write outside wine_prices. Every existing
price is checked to be unchanged before committing. Re-running adds nothing.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

from wine_recommender.config import ARTIFACT_DIR, DATA_DIR
from wine_recommender.ingestion.adapters import wine_enthusiast
from wine_recommender.ingestion.core.normalize import normalize_wine
from wine_recommender.pricing import store

SOURCE = wine_enthusiast.SOURCE_NAME


def plan(conn, path: Path) -> tuple[list[dict], Counter]:
    """Missing prices (without writing) and why any raw price could not be placed."""
    store.require_migrated(conn)
    home = {e: (w, v) for e, w, v in conn.execute(
        "SELECT external_id, wine_id, vintage_id FROM wine_sources WHERE source_name = ? AND external_id IS NOT NULL", (SOURCE,))}
    vintages = {(w, y): v for v, w, y in conn.execute("SELECT vintage_id, wine_id, vintage FROM wine_vintages WHERE vintage IS NOT NULL")}
    held: dict = {}
    for w, v, p in conn.execute("SELECT wine_id, vintage_id, price FROM wine_prices WHERE price_type = 'review' "
                                "AND source_name = ? AND currency = 'USD'", (SOURCE,)):
        held.setdefault((w, v), set()).add(p)
    missing, seen, stats = [], set(), Counter()
    for raw in wine_enthusiast.read_records(path):
        rec = normalize_wine(raw)
        for p in rec.prices if rec else []:
            stats["raw prices"] += 1
            source = rec.sources[0]
            if source.external_id not in home:
                stats["skipped: review not in database"] += 1
                continue
            wine, source_vintage = home[source.external_id]
            vid = None if p.vintage is None else vintages.get((wine, p.vintage))
            if vid != source_vintage or (p.vintage is not None and vid is None):
                stats["skipped: vintage does not match the stored review"] += 1
                continue
            slot = (wine, vid)
            if p.price in held.get(slot, ()) or (slot, p.price) in seen:
                stats["already recorded"] += 1
                continue
            if slot not in held:
                # Not an overwritten price: that slot never had one. Leave it alone.
                stats["skipped: slot holds no price, so nothing was overwritten"] += 1
                continue
            seen.add((slot, p.price))
            missing.append({"wine_id": wine, "vintage_id": vid, "vintage": p.vintage, "price": p.price,
                            "external_id": source.external_id, "raw_title": rec.full_title, "raw_winery": rec.winery})
    stats["to recover"] = len(missing)
    return missing, stats


def _only_prices(action, table, *_):
    if action in (sqlite3.SQLITE_INSERT, sqlite3.SQLITE_UPDATE, sqlite3.SQLITE_DELETE):
        ok = action == sqlite3.SQLITE_INSERT and table == "wine_prices"
        return sqlite3.SQLITE_OK if ok else sqlite3.SQLITE_DENY
    if action in (sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_CREATE_TABLE,
                  sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_CREATE_INDEX):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def snapshot(conn, last_id: int) -> list:
    return conn.execute("SELECT * FROM wine_prices WHERE price_id <= ? ORDER BY price_id", (last_id,)).fetchall()


def recover(conn: sqlite3.Connection, missing: list[dict]) -> int:
    """Append the missing prices in one transaction; rolls back if any check fails."""
    if conn.in_transaction:
        raise RuntimeError("commit or roll back first")
    conn.set_authorizer(_only_prices)
    try:
        with conn:
            last = conn.execute("SELECT COALESCE(MAX(price_id), 0) FROM wine_prices").fetchone()[0]
            before = snapshot(conn, last)
            added = 0
            for m in missing:
                added += store.add_price(conn, m["wine_id"], m["vintage_id"], m["price"], "USD", "review", SOURCE)[1]
            if added != len(missing):
                raise RuntimeError(f"expected {len(missing)} new prices, got {added}; rolled back")
            if snapshot(conn, last) != before:
                raise RuntimeError("existing prices changed; rolled back")
            return added
    finally:
        conn.set_authorizer(None)


def backup_database(conn, folder: Path) -> Path:
    """Full copy of the database, checked page by page count and integrity."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"wines_before_price_recovery_{time.strftime('%Y%m%d_%H%M%S')}.db"
    copy = sqlite3.connect(path)
    try:
        conn.backup(copy)
        ok = copy.execute("PRAGMA quick_check").fetchone()[0]
        n, m = (c.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0] for c in (conn, copy))
    finally:
        copy.close()
    if ok != "ok" or n != m:
        raise RuntimeError(f"backup failed its check ({ok}); nothing was changed")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", type=Path, default=DATA_DIR / "wines.db")
    p.add_argument("--csv", type=Path, default=DATA_DIR / "wines.csv")
    p.add_argument("--report", type=Path, default=ARTIFACT_DIR / "audit" / "recovered_prices.csv")
    p.add_argument("--dry-run", action="store_true", help="report only, write nothing to the database")
    args = p.parse_args(argv)
    for f in (args.db, args.csv):
        if not f.exists():
            p.error(f"file not found: {f}")
    conn = sqlite3.connect(f"file:{args.db.as_posix()}" + ("?mode=ro" if args.dry_run else ""), uri=True)
    try:
        missing, stats = plan(conn, args.csv)
        for k, n in stats.items():
            print(f"{k}: {n:,}")
        if args.dry_run or not missing:
            print("Dry run: nothing written." if args.dry_run else "Nothing to recover.")
            return 0
        before = conn.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0]
        print("Backup:", backup_database(conn, args.db.parent / "processed"), flush=True)
        added = recover(conn, missing)
        print(f"Recovered {added:,} prices: {before:,} rows -> "
              f"{conn.execute('SELECT COUNT(*) FROM wine_prices').fetchone()[0]:,}")
    except RuntimeError as e:
        p.error(str(e))
    finally:
        conn.close()
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(missing[0]))
        w.writeheader()
        w.writerows(missing)
    print("Listed in", args.report)
    print("Next: validate_prices --save, then review_analytics")
    return 0


if __name__ == "__main__":
    sys.exit(main())
