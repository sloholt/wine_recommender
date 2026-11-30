"""Move X-Wines' "The Palm Whispering Angel" (111921) off Whispering Angel, onto The Palm.

    python -m wine_recommender.jobs.fix_whispering_angel            # show what would change
    python -m wine_recommender.jobs.fix_whispering_angel --apply    # back up, then change it

Moves one source record and its user ratings (none is edited or deleted, apart from which
wine and vintage row they point at), recomputes the two averages, and clears the "Grenache"
/ 100% that Whispering Angel had only from The Palm's record. The saved profiles get the
new averages; their vectors are left as they are. Imports nothing; safe to re-run.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

from wine_recommender.config import DATA_DIR
from wine_recommender.database.repository import variety_label
from wine_recommender.recommend.flavor_profiles import PROFILE_DIR

ANGEL, PALM = 12099, 20735
SOURCE, RECORD = "X-Wines", "111921"
LABEL = f"{SOURCE} users"
EXPECTED = 1080  # user ratings of record 111921 in the source file
WRITABLE = {"wines": "U", "wine_grapes": "U", "wine_sources": "U", "user_ratings": "U",
            "wine_ratings": "IU", "wine_vintages": "I", "wine_pairings": "I"}


def rating_ids(path: Path) -> list:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [r[0] for r in csv.reader(f) if r[2] == RECORD]


def _guard(action, table, *_):
    kind = {sqlite3.SQLITE_INSERT: "I", sqlite3.SQLITE_UPDATE: "U"}.get(action)
    if kind:
        return sqlite3.SQLITE_OK if kind in WRITABLE.get(table, "") else sqlite3.SQLITE_DENY
    if action in (sqlite3.SQLITE_DELETE, sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_CREATE_TABLE):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def _one(conn, sql, *args):
    row = conn.execute(sql, args).fetchone()
    return row[0] if row else None


def is_fixed(conn) -> bool:
    owner = _one(conn, "SELECT wine_id FROM wine_sources WHERE source_name = ? AND external_id = ?", SOURCE, RECORD)
    if owner not in (ANGEL, PALM):
        raise RuntimeError(f"record {RECORD} is on wine {owner}; nothing changed")
    return owner == PALM


def fix(conn, ids: list, expected: int = EXPECTED) -> dict:
    """The correction, in one transaction; any surprise rolls everything back."""
    level, conn.isolation_level = conn.isolation_level, None
    conn.execute("BEGIN IMMEDIATE")
    try:
        conn.set_authorizer(_guard)
        marks = ",".join("?" * len(ids))
        moving = conn.execute(
            f"""SELECT u.user_rating_id, v.vintage_id, v.vintage FROM user_ratings u LEFT JOIN wine_vintages v USING (vintage_id)
                WHERE u.source = ? AND u.wine_id = ? AND u.external_id IN ({marks})""", (SOURCE, ANGEL, *ids)).fetchall()
        if not len(moving) == len(set(ids)) == expected:
            raise RuntimeError(f"expected {expected} ratings, file has {len(set(ids))}, Whispering Angel has {len(moving)}")
        ratings = """SELECT user_rating_id, source, user_id, score, scale, rated_at, external_id
                     FROM user_ratings WHERE wine_id IN (?, ?) ORDER BY 1"""
        before = conn.execute(ratings, (ANGEL, PALM)).fetchall()
        if conn.execute("""UPDATE wine_sources SET wine_id = ? WHERE source_name = ? AND external_id = ?
                           AND wine_id = ? AND vintage_id IS NULL""", (PALM, SOURCE, RECORD, ANGEL)).rowcount != 1:
            raise RuntimeError("the source record is not where it should be")
        vintage = {}
        for rid, old, year in moving:
            if old not in vintage:
                new = None
                if old is not None:
                    new = _one(conn, "SELECT vintage_id FROM wine_vintages WHERE wine_id = ? AND vintage IS ?", PALM, year)
                    if new is None:
                        new = conn.execute("INSERT INTO wine_vintages (wine_id, vintage) VALUES (?, ?)", (PALM, year)).lastrowid
                vintage[old] = new
            conn.execute("UPDATE user_ratings SET wine_id = ?, vintage_id = ? WHERE user_rating_id = ?", (PALM, vintage[old], rid))
        # Both X-Wines records list these foods, so Whispering Angel keeps them too.
        conn.execute("""INSERT INTO wine_pairings (wine_id, food_id, source) SELECT ?, food_id, source FROM wine_pairings
                        WHERE wine_id = ? AND source = ? ON CONFLICT DO NOTHING""", (PALM, ANGEL, SOURCE))
        cleared = conn.execute("UPDATE wines SET varietal = NULL WHERE wine_id = ? AND varietal = 'Grenache'", (ANGEL,)).rowcount
        cleared += conn.execute("""UPDATE wine_grapes SET blend_percentage = NULL WHERE wine_id = ? AND blend_percentage = 100
                                   AND grape_id = (SELECT grape_id FROM grapes WHERE name = 'Grenache')""", (ANGEL,)).rowcount
        if cleared != 2:
            raise RuntimeError("Whispering Angel's grape values are not the ones expected")
        averages = {}
        for wine in (ANGEL, PALM):
            avg, scale, n = conn.execute(
                """SELECT ROUND(AVG(score * 1.0 / scale) * MAX(scale), 3), MAX(scale), COUNT(*)
                   FROM user_ratings WHERE source = ? AND wine_id = ?""", (SOURCE, wine)).fetchone()
            if not conn.execute("UPDATE wine_ratings SET score = ?, scale = ?, rating_count = ? WHERE wine_id = ? AND source = ?",
                                (avg, scale, n, wine, LABEL)).rowcount:
                conn.execute("INSERT INTO wine_ratings (wine_id, score, scale, rating_count, source) VALUES (?,?,?,?,?)",
                             (wine, avg, scale, n, LABEL))
            averages[wine] = (avg, n)
        if conn.execute(ratings, (ANGEL, PALM)).fetchall() != before:
            raise RuntimeError("a user rating's own values changed")
        conn.set_authorizer(None)
        conn.execute("COMMIT")
        return averages
    except BaseException:
        conn.set_authorizer(None)
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.isolation_level = level


def update_profiles(conn, folder: Path, backups: Path) -> bool:
    """Put the two wines' averages and variety into the saved profile metadata."""
    path = folder / "meta.parquet"
    meta = pd.read_parquet(path)
    old = meta.copy()
    for wine in (ANGEL, PALM):
        at = meta.index[meta.wine_id == wine]
        score, n = conn.execute("SELECT score, rating_count FROM wine_ratings WHERE wine_id = ? AND source = ?", (wine, LABEL)).fetchone()
        varietal, blend, style, color = conn.execute(
            "SELECT varietal, blend_type, style, color FROM wines WHERE wine_id = ?", (wine,)).fetchone()
        meta.loc[at, "user_score"] = round(score, 2)
        meta.loc[at, "n_user_ratings"] = n
        meta.loc[at, "variety"] = variety_label(varietal, blend, meta.loc[at[0], "grapes"], style, color)
    if meta.equals(old):
        return False
    backups.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, backups / f"profiles_meta_before_whispering_angel_{time.strftime('%Y%m%d_%H%M%S')}.parquet")
    meta.to_parquet(path.with_suffix(".tmp"), index=False)
    os.replace(path.with_suffix(".tmp"), path)
    return True


def backup(conn, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"wines_before_whispering_angel_{time.strftime('%Y%m%d_%H%M%S')}.db"
    copy = sqlite3.connect(path)
    try:
        conn.backup(copy)
        ok = copy.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        copy.close()
    if ok != "ok":
        raise RuntimeError(f"backup failed its check ({ok}); nothing was changed")
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", type=Path, default=DATA_DIR / "wines.db")
    p.add_argument("--ratings", type=Path, default=DATA_DIR / "raw" / "XWines_Full_21M_ratings.csv")
    p.add_argument("--profiles", type=Path, default=PROFILE_DIR)
    p.add_argument("--apply", action="store_true")
    args = p.parse_args(argv)
    conn = sqlite3.connect(f"file:{args.db.as_posix()}" + ("?mode=rw" if args.apply else "?mode=ro"), uri=True)
    try:
        done = is_fixed(conn)
        if not args.apply:
            print("Already corrected." if done else f"Would move record {RECORD} and {len(rating_ids(args.ratings)):,} ratings to wine {PALM}.")
            return 0
        if not done:
            ids = rating_ids(args.ratings)
            print("Backup:", backup(conn, args.db.parent / "processed"), flush=True)
            print("Averages:", fix(conn, ids))
        print("Profiles updated:", update_profiles(conn, args.profiles, args.db.parent / "processed"))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
