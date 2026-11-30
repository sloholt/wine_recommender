"""Price storage: schema upgrade, reading, recording and review flags.

    python -m wine_recommender.pricing.store migrate --dry-run
    python -m wine_recommender.pricing.store migrate

The migration only adds columns and tables and fills the NEW columns. It copies
wine_prices to data/processed/ first, proves in the same transaction that no original
value changed, and rolls back otherwise. Running it again does nothing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import sqlite3
import sys
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from wine_recommender.config import DATA_DIR
from wine_recommender.pricing import rules

_TYPES = ", ".join(f"'{t}'" for t in rules.PRICE_TYPES)
NEW_COLUMNS = {
    "price_type": f"TEXT NOT NULL DEFAULT 'unknown' CHECK (price_type IN ({_TYPES}))",
    "source_name": "TEXT",
    "bottle_ml": "INTEGER",
}
ORIGINAL = "price_id, wine_id, vintage_id, price, currency, retailer, source_url, observed_at"
FLAGS_SQL = """
CREATE TABLE IF NOT EXISTS price_flags (
    price_id   INTEGER NOT NULL REFERENCES wine_prices(price_id),
    rule       TEXT NOT NULL,
    severity   TEXT NOT NULL,
    detail     TEXT,
    status     TEXT NOT NULL DEFAULT 'open'
               CHECK (status IN ('open', 'dismissed', 'confirmed', 'cleared')),
    note       TEXT,
    first_seen TEXT NOT NULL,
    last_seen  TEXT NOT NULL,
    PRIMARY KEY (price_id, rule)
)"""
# Only what the stored records prove; anything else stays 'unknown'.
BACKFILL = [
    """UPDATE wine_prices SET price_type = 'critic_average', source_name = (SELECT s.source_name
         FROM wine_sources s WHERE s.source_url = wine_prices.source_url AND s.wine_id = wine_prices.wine_id LIMIT 1)
       WHERE price_type = 'unknown' AND source_name IS NULL AND EXISTS (SELECT 1 FROM wine_sources s
         WHERE s.source_name = 'James Suckling' AND s.wine_id = wine_prices.wine_id AND s.source_url = wine_prices.source_url)""",
    """UPDATE wine_prices SET price_type = 'catalog', source_name = 'Wine Information (Kaggle)'
       WHERE price_type = 'unknown' AND source_name IS NULL AND currency = 'KRW' AND source_url IS NULL
         AND EXISTS (SELECT 1 FROM wine_sources s WHERE s.source_name = 'Wine Information (Kaggle)' AND s.wine_id = wine_prices.wine_id)""",
    """UPDATE wine_prices SET price_type = 'review', source_name = 'Wine Enthusiast'
       WHERE price_type = 'unknown' AND source_name IS NULL AND currency = 'USD' AND source_url IS NULL
         AND EXISTS (SELECT 1 FROM wine_sources s WHERE s.source_name = 'Wine Enthusiast'
                     AND s.wine_id = wine_prices.wine_id AND s.vintage_id IS wine_prices.vintage_id)""",
]


# ---- schema -----------------------------------------------------------------------
def columns(conn) -> set:
    return {r[1] for r in conn.execute("PRAGMA table_info(wine_prices)")}


def is_migrated(conn) -> bool:
    flags = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'price_flags'").fetchone()
    return bool(flags) and set(NEW_COLUMNS) <= columns(conn)


def require_migrated(conn) -> None:
    if not is_migrated(conn):
        raise RuntimeError("This database predates the price update. Run: "
                           "python -m wine_recommender.pricing.store migrate")


def checksum(conn) -> tuple[int, str]:
    h, n = hashlib.sha256(), 0
    for row in conn.execute(f"SELECT {ORIGINAL} FROM wine_prices ORDER BY price_id"):
        h.update(repr(tuple(row)).encode())
        n += 1
    return n, h.hexdigest()


def migrate(conn: sqlite3.Connection) -> dict:
    """Additive, idempotent upgrade in one transaction. Returns what it did."""
    if conn.in_transaction:
        raise RuntimeError("commit or roll back before migrating")
    conn.execute("BEGIN IMMEDIATE")
    try:
        before = checksum(conn)
        added = [c for c in NEW_COLUMNS if c not in columns(conn)]
        for c in added:
            conn.execute(f"ALTER TABLE wine_prices ADD COLUMN {c} {NEW_COLUMNS[c]}")
        conn.execute(FLAGS_SQL)
        filled = [conn.execute(sql).rowcount for sql in BACKFILL]
        if checksum(conn) != before:
            raise RuntimeError("original price values changed; rolled back")
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    types = dict(tuple(r) for r in conn.execute("SELECT price_type, COUNT(*) FROM wine_prices GROUP BY 1"))
    return {"rows": before[0], "added": added, "labelled": sum(filled), "types": types}


def backup_prices(conn, folder: Path) -> Path:
    """Copy the whole wine_prices table into its own small SQLite file."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"wine_prices_before_migration_{time.strftime('%Y%m%d_%H%M%S')}.db"
    conn.execute("ATTACH ? AS bak", (str(path),))
    try:
        conn.execute("CREATE TABLE bak.wine_prices AS SELECT * FROM main.wine_prices")
        conn.commit()
        n, m = (conn.execute(f"SELECT COUNT(*) FROM {t}.wine_prices").fetchone()[0] for t in ("main", "bak"))
    finally:
        conn.execute("DETACH bak")
    if n != m:
        raise RuntimeError(f"backup incomplete ({m} of {n} rows)")
    return path


# ---- reading ----------------------------------------------------------------------
def load_rows(conn) -> pd.DataFrame:
    require_migrated(conn)
    return pd.read_sql_query(
        """SELECT p.price_id, p.wine_id, v.vintage, p.price, p.currency, p.bottle_ml, p.price_type,
                  p.retailer, p.source_name, p.source_url, p.observed_at, c.name AS country, w.varietal, w.color, w.style,
                  w.name || ' ' || COALESCE(w.full_title, '') AS title
           FROM wine_prices p JOIN wines w ON w.wine_id = p.wine_id
           LEFT JOIN wine_vintages v ON v.vintage_id = p.vintage_id
           LEFT JOIN regions r ON r.region_id = w.region_id
           LEFT JOIN countries c ON c.country_id = r.country_id ORDER BY p.price_id""", conn)


def decisions(conn) -> dict:
    return {(p, r): s for p, r, s in conn.execute(
        "SELECT price_id, rule, status FROM price_flags WHERE status IN ('dismissed', 'confirmed')")}


def wine_price_summary(conn, today: Optional[dt.date] = None) -> pd.DataFrame:
    """rules.PRICE_COLS for every wine with a price. Validation runs here every time,
    so estimates never depend on someone remembering to run the validator."""
    rows = load_rows(conn)
    return rules.summarize(rows, rules.apply_decisions(rules.validate(rows, today), decisions(conn)))


# ---- writing ----------------------------------------------------------------------
def add_price(conn, wine_id, vintage_id, price, currency, price_type="unknown", source_name=None,
              retailer=None, source_url=None, observed_at=None, bottle_ml=None) -> tuple[int, bool]:
    """Append a price. An identical record is reused (so re-imports are safe); a
    different price is ALWAYS a new row, so no recorded price is ever overwritten."""
    row = conn.execute(
        """SELECT price_id, bottle_ml FROM wine_prices WHERE wine_id = ? AND vintage_id IS ? AND price = ?
             AND currency = ? AND price_type = ? AND source_name IS ? AND retailer IS ? AND source_url IS ?
             AND observed_at IS ? AND (bottle_ml IS ? OR bottle_ml IS NULL OR ? IS NULL)""",
        (wine_id, vintage_id, price, currency, price_type, source_name, retailer, source_url,
         observed_at, bottle_ml, bottle_ml)).fetchone()
    if row:
        if row[1] is None and bottle_ml is not None:  # fill in a size that wasn't recorded
            conn.execute("UPDATE wine_prices SET bottle_ml = ? WHERE price_id = ?", (bottle_ml, row[0]))
        return row[0], False
    cur = conn.execute(
        """INSERT INTO wine_prices (wine_id, vintage_id, price, currency, price_type, source_name,
             retailer, source_url, observed_at, bottle_ml) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (wine_id, vintage_id, price, currency, price_type, source_name, retailer, source_url, observed_at, bottle_ml))
    return cur.lastrowid, True


def record_retail_price(conn, wine_id: int, price: float, currency: str, retailer: str, observed_at: str,
                        bottle_ml: int, source_url: str, vintage: Optional[int] = None,
                        source_name: Optional[str] = None, today: Optional[dt.date] = None) -> tuple[int, bool]:
    """Record one retailer's price on one date. Every field is required: nothing is
    defaulted or inferred, because an incomplete price can't be shown as current."""
    require_migrated(conn)
    today = today or dt.date.today()
    problems = []
    if not isinstance(price, (int, float)) or not 0 < price < 1_000_000:
        problems.append("price must be a positive number")
    if not rules.valid_currency(currency):
        problems.append("currency must be a 3-letter code such as USD")
    if not str(retailer or "").strip():
        problems.append("retailer is required")
    seen = rules.parse_date(observed_at)
    if seen is None or seen > today:
        problems.append("observed_at must be a past or present date, YYYY-MM-DD")
    if not isinstance(bottle_ml, int) or not 20 <= bottle_ml <= 30000:
        problems.append("bottle_ml must be a whole number of millilitres")
    if not str(source_url or "").startswith(("http://", "https://")):
        problems.append("source_url must be the web address where the price was seen")
    if conn.execute("SELECT 1 FROM wines WHERE wine_id = ?", (wine_id,)).fetchone() is None:
        problems.append(f"wine_id {wine_id} does not exist")
    vintage_id = None
    if vintage is not None and not problems:
        row = conn.execute("SELECT vintage_id FROM wine_vintages WHERE wine_id = ? AND vintage = ?", (wine_id, vintage)).fetchone()
        if not 1800 <= vintage <= today.year + 1:
            problems.append(f"vintage {vintage} is not plausible")
        else:
            vintage_id = row[0] if row else conn.execute(
                "INSERT INTO wine_vintages (wine_id, vintage) VALUES (?, ?)", (wine_id, vintage)).lastrowid
    if problems:
        raise ValueError("; ".join(problems))
    return add_price(conn, wine_id, vintage_id, float(price), currency, "retail", source_name,
                     str(retailer).strip(), source_url, seen.isoformat(), bottle_ml)


def save_flags(conn, flags: pd.DataFrame, today: Optional[dt.date] = None) -> None:
    """Store flags for review. People's decisions are kept; flags that no longer apply
    become 'cleared'. Prices themselves are not touched."""
    now = (today or dt.date.today()).isoformat()
    conn.executemany(
        """INSERT INTO price_flags (price_id, rule, severity, detail, first_seen, last_seen) VALUES (?,?,?,?,?,?)
           ON CONFLICT(price_id, rule) DO UPDATE SET severity = excluded.severity, detail = excluded.detail,
             last_seen = excluded.last_seen, status = CASE status WHEN 'cleared' THEN 'open' ELSE status END""",
        [(int(f.price_id), f.rule, f.severity, f.detail, now, now) for f in flags.itertuples()])
    found = set(zip(flags.price_id.astype(int), flags.rule))
    gone = [tuple(r) for r in conn.execute("SELECT price_id, rule FROM price_flags WHERE status = 'open'") if tuple(r) not in found]
    conn.executemany("UPDATE price_flags SET status = 'cleared' WHERE price_id = ? AND rule = ?", gone)


def decide(conn, price_id: int, rule: str, status: str, note: str) -> None:
    """A person's decision on a flag: 'dismissed' (the price is fine) or 'confirmed' (it is wrong)."""
    if status not in ("dismissed", "confirmed", "open"):
        raise ValueError("status must be dismissed, confirmed or open")
    cur = conn.execute("UPDATE price_flags SET status = ?, note = ? WHERE price_id = ? AND rule = ?", (status, note, price_id, rule))
    if cur.rowcount == 0:
        raise ValueError(f"no flag {rule!r} on price {price_id}; run the validator first")


def main(argv=None):
    p = argparse.ArgumentParser(description="Upgrade the price tables (additive).")
    p.add_argument("command", choices=["migrate"])
    p.add_argument("--db", type=Path, default=DATA_DIR / "wines.db")
    p.add_argument("--dry-run", action="store_true", help="show what is needed, write nothing")
    args = p.parse_args(argv)
    if not args.db.exists():
        p.error(f"database not found: {args.db}")
    if args.dry_run:
        conn = sqlite3.connect(f"file:{args.db.as_posix()}?mode=ro", uri=True)
        print("Already migrated." if is_migrated(conn) else
              f"Would add {[c for c in NEW_COLUMNS if c not in columns(conn)]} and price_flags to {checksum(conn)[0]:,} prices.")
        conn.close()
        return 0
    conn = sqlite3.connect(args.db, isolation_level=None)
    try:
        if not is_migrated(conn):
            print("Backup:", backup_prices(conn, args.db.parent / "processed"))
        print(migrate(conn))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
