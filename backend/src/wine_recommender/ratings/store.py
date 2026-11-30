"""Rating storage: one row per review, never overwritten by a different one.

A rating is identified by the review it came from: source + the source's own review id
(+ vintage, because one Vivino id covers several). The review text stays in wine_sources
under the same source and id; review_hash is its fingerprint. An incoming rating is:

  new review      unknown id                           -> new row
  duplicate       same id, same values                 -> nothing
  correction      same id, same text, other score      -> row updated, old values in rating_history
  snapshot        same id, average of MORE ratings     -> row updated, old values in rating_history
  stale           superseded, or average of fewer      -> nothing (so old files can be re-imported)
  conflict        same id, DIFFERENT text or vintage   -> row kept; the incoming rating and its text go to
                                                          rating_history for a person to look at

The same text republished under another id (one review in two critic lists) is kept as
its own row, but unique_ratings() counts it once.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import sqlite3
from typing import Optional

from wine_recommender.ingestion.core.normalize import fold

NEW_COLUMNS = {"external_id": "TEXT", "review_hash": "TEXT"}
ORIGINAL = "rating_id, wine_id, vintage_id, score, scale, rating_count, reviewer, source, source_url"
HISTORY_SQL = """
CREATE TABLE IF NOT EXISTS rating_history (
    history_id   INTEGER PRIMARY KEY,
    rating_id    INTEGER NOT NULL REFERENCES wine_ratings(rating_id),
    reason       TEXT NOT NULL CHECK (reason IN ('correction', 'snapshot', 'conflict')),
    score        REAL NOT NULL,
    scale        REAL NOT NULL,
    rating_count INTEGER,
    reviewer     TEXT,
    review_hash  TEXT,
    vintage      INTEGER,
    source_url   TEXT,
    review_text  TEXT,                -- a conflict's text (it is stored nowhere else)
    recorded_at  TEXT NOT NULL
)"""
INDEX_SQL = """CREATE UNIQUE INDEX IF NOT EXISTS ux_wine_ratings_review
    ON wine_ratings(source, external_id, COALESCE(vintage_id, 0)) WHERE external_id IS NOT NULL"""
HISTORY_INDEX_SQL = "CREATE INDEX IF NOT EXISTS ix_rating_history ON rating_history(rating_id)"


def review_hash(text: Optional[str]) -> Optional[str]:
    """Fingerprint of a review's words (case, accents and punctuation ignored)."""
    words = fold(text or "")
    return hashlib.sha1(words.encode("utf-8")).hexdigest()[:20] if words else None


def is_migrated(conn) -> bool:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(wine_ratings)")}
    table = conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'rating_history'").fetchone()
    return bool(table) and set(NEW_COLUMNS) <= cols


def require_migrated(conn) -> None:
    if not is_migrated(conn):
        raise RuntimeError("Importing into this database could overwrite critic ratings. Run first: "
                           "python -m wine_recommender.jobs.recover_ratings --dry-run")


def migrate(conn) -> None:
    """Additive and idempotent. Runs inside the caller's transaction."""
    cols = {r[1] for r in conn.execute("PRAGMA table_info(wine_ratings)")}
    for name, kind in NEW_COLUMNS.items():
        if name not in cols:
            conn.execute(f"ALTER TABLE wine_ratings ADD COLUMN {name} {kind}")
    for sql in (HISTORY_SQL, INDEX_SQL, HISTORY_INDEX_SQL):
        conn.execute(sql)


def unique_ratings(conn) -> str:
    """Table expression for aggregates: each review once, however often it was republished."""
    if "review_hash" not in {r[1] for r in conn.execute("PRAGMA table_info(wine_ratings)")}:
        return "wine_ratings"
    return """(SELECT r.* FROM wine_ratings r WHERE r.review_hash IS NULL OR NOT EXISTS (
        SELECT 1 FROM wine_ratings d WHERE d.wine_id = r.wine_id AND d.rating_id < r.rating_id
          AND d.vintage_id IS r.vintage_id AND d.source IS r.source AND d.reviewer IS r.reviewer
          AND d.review_hash = r.review_hash AND d.score = r.score AND d.scale = r.scale))"""


def add_rating(conn: sqlite3.Connection, wine_id: int, vintage_id: Optional[int], r,
               external_id: Optional[str] = None, text: Optional[str] = None) -> str:
    """Store one ingestion Rating. Returns what it was (see the module docstring)."""
    digest = review_hash(text) if r.rating_count is None else None  # an average is not a review
    new = (r.score, r.scale, r.rating_count, r.reviewer)

    def insert():
        conn.execute(
            """INSERT INTO wine_ratings (wine_id, vintage_id, score, scale, rating_count, reviewer, source,
                 source_url, external_id, review_hash) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (wine_id, vintage_id, *new, r.source, r.source_url, external_id, digest))
        return "new"

    same_slot = """wine_id = ? AND vintage_id IS ? AND source IS ? AND reviewer IS ? AND source_url IS ?
                   AND score = ? AND scale = ? AND rating_count IS ? AND external_id IS NULL"""
    slot = (wine_id, vintage_id, r.source, r.reviewer, r.source_url, r.score, r.scale, r.rating_count)
    if external_id is None:  # no review id: only an identical rating can be called a duplicate
        found = conn.execute(f"SELECT 1 FROM wine_ratings WHERE {same_slot}", slot).fetchone()
        return "duplicate" if found else insert()

    # A critic's review has one vintage; one community id covers a wine's every vintage.
    row = conn.execute(
        """SELECT rating_id, score, scale, rating_count, reviewer, review_hash, vintage_id FROM wine_ratings
           WHERE source = ? AND external_id = ? AND (COALESCE(vintage_id, 0) = ? OR ?)""",
        (r.source, external_id, vintage_id or 0, r.rating_count is None)).fetchone()
    if row is None:
        # A row stored before review ids existed, with exactly these values: give it its id.
        old = conn.execute(f"SELECT rating_id FROM wine_ratings WHERE {same_slot} ORDER BY rating_id", slot).fetchone()
        if old is None:
            return insert()
        conn.execute("UPDATE wine_ratings SET external_id = ?, review_hash = ? WHERE rating_id = ?", (external_id, digest, old[0]))
        return "duplicate"

    rid, have, known, moved = row[0], tuple(row)[1:5], row[5], row[6] != vintage_id
    other_text = bool(digest and known and digest != known)
    if have == new and not other_text and not moved:
        if digest and not known:
            conn.execute("UPDATE wine_ratings SET review_hash = ? WHERE rating_id = ?", (digest, rid))
        return "duplicate"
    if moved or other_text:
        reason = "conflict"
    elif r.rating_count is not None:
        if have[2] is not None and r.rating_count < have[2]:
            return "stale"
        reason = "conflict" if r.rating_count == have[2] else "snapshot"
    else:
        reason = "correction" if digest == known else "conflict"
    year = conn.execute("SELECT vintage FROM wine_vintages WHERE vintage_id = ?", (vintage_id,)).fetchone()
    year = year[0] if year else None
    seen = """SELECT 1 FROM rating_history WHERE rating_id = ? AND score = ? AND scale = ?
              AND rating_count IS ? AND reviewer IS ? AND """
    if reason == "conflict":
        if conn.execute(seen + "reason = 'conflict' AND review_hash IS ? AND vintage IS ?", (rid, *new, digest, year)).fetchone():
            return "stale"
        values, mark, url, kept_text = new, digest, r.source_url, text
    else:
        if conn.execute(seen + "reason <> 'conflict'", (rid, *new)).fetchone():
            return "stale"
        # same text as before, so wine_sources already holds it
        values, mark, kept_text = have, known, None
        url = conn.execute("SELECT source_url FROM wine_ratings WHERE rating_id = ?", (rid,)).fetchone()[0]
    conn.execute("""INSERT INTO rating_history (rating_id, reason, score, scale, rating_count, reviewer, review_hash,
                      vintage, source_url, review_text, recorded_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                 (rid, reason, *values, mark, year, url, kept_text, dt.date.today().isoformat()))
    if reason != "conflict":
        conn.execute("UPDATE wine_ratings SET score = ?, scale = ?, rating_count = ?, reviewer = ? WHERE rating_id = ?", (*new, rid))
    return reason
