"""Recover critic ratings the old importer collapsed into one row.

    python -m wine_recommender.jobs.recover_ratings --dry-run    # proposal only
    python -m wine_recommender.jobs.recover_ratings --apply      # after reviewing it

The old importer found "the same rating" by wine + vintage + source + reviewer + link, so
a critic's second review of a wine replaced the first. This re-reads the source files and
  1. gives every stored rating the id and text fingerprint of the review it came from;
  2. adds the critic reviews that have no row.
No stored score, reviewer, wine or vintage changes: SQLite is told to refuse any other
write. Community averages (Vivino) get ids but no new rows. Safe to re-run.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from wine_recommender.config import ARTIFACT_DIR, DATA_DIR
from wine_recommender.ingestion.adapters import famous_wines, top100_json, vivino, wine_enthusiast
from wine_recommender.ingestion.core.normalize import normalize_wine
from wine_recommender.ratings import store


def source_files(data: Path) -> list:
    raw = data / "raw"
    return [("Wine Enthusiast", wine_enthusiast, [data / "wines.csv"]),
            ("James Suckling", top100_json, sorted((raw / "top100json").glob("*.json"))),
            ("Vivino", vivino, sorted((raw / "vivino").glob("vivino_wines*.csv"))),
            ("Vivino famous wines", famous_wines, [raw / "famous_wines" / "data.csv"])]


def read(adapter, files):
    for f in files:
        for raw in adapter.read_records(f):
            rec = normalize_wine(raw)
            for r in rec.ratings if rec else []:
                yield rec, rec.sources[0], r


def plan(conn, data: Path = DATA_DIR) -> dict:
    """{'assign': [(rating_id, external_id, hash)], 'add': [row dicts], 'stats', 'at_risk'}. Writes nothing."""
    has_ids = "external_id" in {r[1] for r in conn.execute("PRAGMA table_info(wine_ratings)")}
    home = {(s, e): (w, v) for s, e, w, v in conn.execute(
        "SELECT source_name, external_id, wine_id, vintage_id FROM wine_sources WHERE external_id IS NOT NULL")}
    years = {(w, y): v for v, w, y in conn.execute("SELECT vintage_id, wine_id, vintage FROM wine_vintages WHERE vintage IS NOT NULL")}
    rows, taken = defaultdict(list), {}
    for rid, w, v, score, scale, n, who, src, url, ext in conn.execute(
            f"SELECT {store.ORIGINAL}, {'external_id' if has_ids else 'NULL'} FROM wine_ratings ORDER BY rating_id"):
        rows[(w, v, src, who, url)].append({"id": rid, "values": (score, scale, n), "ext": ext})
        if ext is not None:
            taken[(src, ext, v or 0)] = rid
    assign, add, at_risk, stats = [], [], [], Counter()
    for label, adapter, files in source_files(data):
        files = [f for f in files if f.exists()]
        if not files:
            stats[f"{label}: files not found, skipped"] += 1
            continue
        slots: dict = defaultdict(dict)
        for rec, src, r in read(adapter, files):
            stats[f"{label}: ratings in files"] += 1
            where = home.get((src.name, src.external_id))
            if where is None:
                stats[f"{label}: review not in database"] += 1
                continue
            wine = where[0]
            vid = None if r.vintage is None else years.get((wine, r.vintage))
            if r.vintage is not None and vid is None:
                stats[f"{label}: vintage not in database"] += 1
                continue
            reviews = slots[(wine, vid, r.source, r.reviewer, r.source_url)]
            reviews.pop(src.external_id, None)  # files repeat reviews: keep the order the last copies had
            reviews[src.external_id] = (rec, src, r)
        for slot, reviews in slots.items():
            wine, vid, source, reviewer, url = slot
            held = rows.get(slot, [])
            free = [h for h in held if h["ext"] is None]
            # The surviving row is the LAST review the old importer saw, so match from the end.
            for ext, (rec, src, r) in reversed(list(reviews.items())):
                if (source, ext, vid or 0) in taken:
                    stats[f"{label}: already identified"] += 1
                    continue
                values = (r.score, r.scale, r.rating_count)
                match = next((h for h in free if h["values"] == values), None)
                digest = store.review_hash(src.tasting_note) if r.rating_count is None else None
                if match:
                    free.remove(match)
                    assign.append((match["id"], ext, digest))
                    taken[(source, ext, vid or 0)] = match["id"]
                    stats[f"{label}: stored rating identified"] += 1
                elif r.rating_count is not None:
                    stats[f"{label}: community average without a row (not added)"] += 1
                elif where_ok(home, src, wine, vid):
                    add.append({"label": label, "wine_id": wine, "vintage_id": vid, "vintage": r.vintage, "score": r.score,
                                "scale": r.scale, "rating_count": r.rating_count, "reviewer": reviewer, "source": source,
                                "source_url": url, "external_id": ext, "review_hash": digest, "title": rec.full_title,
                                "text": src.tasting_note, "rating_obj": r})
                    taken[(source, ext, vid or 0)] = -1
                    stats[f"{label}: collapsed review to add"] += 1
                else:
                    stats[f"{label}: vintage does not match the stored review"] += 1
            last = next(reversed(reviews.values()))[2]
            if held and held[0]["values"] != (last.score, last.scale, last.rating_count):
                at_risk.append({"label": label, "rating_id": held[0]["id"], "wine_id": wine, "vintage_id": vid, "reviewer": reviewer,
                                "stored_score": held[0]["values"][0], "reimport_would_set": last.score,
                                "stored_count": held[0]["values"][2], "reimport_count": last.rating_count})
    add.reverse()
    known = {rid for rid, *_ in assign} | set(taken.values())
    stats["stored ratings left without a review id"] = sum(h["id"] not in known for hs in rows.values() for h in hs)
    return {"assign": assign, "add": add, "stats": stats, "at_risk": at_risk}


def where_ok(home, src, wine, vid) -> bool:
    return home.get((src.name, src.external_id)) == (wine, vid)


def duplicates(conn, proposal) -> set:
    """External ids in the proposal whose text and score repeat a review that will have a row."""
    ids = {rid: (e, h) for rid, e, h in proposal["assign"]}
    seen, out = set(), set()
    for rid, w, v, s, who, score, scale in conn.execute("SELECT rating_id, wine_id, vintage_id, source, reviewer, score, scale FROM wine_ratings"):
        h = ids.get(rid, (None, None))[1]
        if h:
            key = (w, v, s, who, h, score, scale)
            if key in seen:
                out.add((s, ids[rid][0]))
            seen.add(key)
    for a in proposal["add"]:
        key = (a["wine_id"], a["vintage_id"], a["source"], a["reviewer"], a["review_hash"], a["score"], a["scale"])
        if a["review_hash"] and key in seen:
            out.add((a["source"], a["external_id"]))
        seen.add(key)
    return out


def _guard(action, table, column, *_):
    if action == sqlite3.SQLITE_INSERT:
        return sqlite3.SQLITE_OK if table == "wine_ratings" else sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_UPDATE:
        return sqlite3.SQLITE_OK if table == "wine_ratings" and column in store.NEW_COLUMNS else sqlite3.SQLITE_DENY
    if action in (sqlite3.SQLITE_DELETE, sqlite3.SQLITE_ALTER_TABLE, sqlite3.SQLITE_DROP_TABLE, sqlite3.SQLITE_CREATE_TABLE,
                  sqlite3.SQLITE_DROP_INDEX, sqlite3.SQLITE_CREATE_INDEX):
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def recover(conn: sqlite3.Connection, proposal: dict) -> int:
    """Apply a plan in one transaction; everything rolls back if any check fails."""
    if conn.in_transaction:
        raise RuntimeError("commit or roll back first")
    level, conn.isolation_level = conn.isolation_level, None
    conn.execute("BEGIN IMMEDIATE")
    try:
        last = conn.execute("SELECT COALESCE(MAX(rating_id), 0) FROM wine_ratings").fetchone()[0]
        query = f"SELECT {store.ORIGINAL} FROM wine_ratings WHERE rating_id <= ? ORDER BY rating_id"
        before = conn.execute(query, (last,)).fetchall()
        store.migrate(conn)
        conn.set_authorizer(_guard)
        conn.executemany("UPDATE wine_ratings SET external_id = ?, review_hash = ? WHERE rating_id = ? AND external_id IS NULL",
                         [(e, h, rid) for rid, e, h in proposal["assign"]])
        results = Counter(store.add_rating(conn, a["wine_id"], a["vintage_id"], a["rating_obj"], a["external_id"], a["text"])
                          for a in proposal["add"])
        if results != Counter({"new": len(proposal["add"])} if proposal["add"] else {}):
            raise RuntimeError(f"unexpected result {dict(results)}; rolled back")
        if conn.execute(query, (last,)).fetchall() != before:
            raise RuntimeError("a stored rating changed; rolled back")
        conn.set_authorizer(None)
        conn.execute("COMMIT")
        return results["new"]
    except BaseException:
        conn.set_authorizer(None)
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.isolation_level = level


def backup_database(conn, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"wines_before_rating_recovery_{time.strftime('%Y%m%d_%H%M%S')}.db"
    copy = sqlite3.connect(path)
    try:
        conn.backup(copy)
        ok = copy.execute("PRAGMA quick_check").fetchone()[0]
        n, m = (c.execute("SELECT COUNT(*) FROM wine_ratings").fetchone()[0] for c in (conn, copy))
    finally:
        copy.close()
    if ok != "ok" or n != m:
        raise RuntimeError(f"backup failed its check ({ok}); nothing was changed")
    return path


def write_report(conn, proposal, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    name = {w: (n, y) for w, n, y in conn.execute("SELECT w.wine_id, w.name, wy.name FROM wines w LEFT JOIN wineries wy USING (winery_id)")}
    year = dict(conn.execute("SELECT vintage_id, vintage FROM wine_vintages WHERE vintage_id IN (SELECT vintage_id FROM wine_ratings)"))
    ids = {rid: e for rid, e, _ in proposal["assign"]}
    repeats = duplicates(conn, proposal)
    risk = [{"winery": name[r["wine_id"]][1], "wine": name[r["wine_id"]][0], "vintage": year.get(r["vintage_id"]), **r,
             "proposed_score": r["stored_score"], "proposed_review_id": ids.get(r["rating_id"])} for r in proposal["at_risk"]]
    added = [{k: v for k, v in a.items() if k != "rating_obj"} | {
        "winery": name[a["wine_id"]][1], "wine": name[a["wine_id"]][0],
        "counted_in_averages": (a["source"], a["external_id"]) not in repeats} for a in proposal["add"]]
    for file, data in (("ratings_at_risk.csv", risk), ("ratings_to_add.csv", added)):
        with open(folder / file, "w", newline="", encoding="utf-8-sig") as f:
            if data:
                w = csv.DictWriter(f, list(data[0]))
                w.writeheader()
                w.writerows(data)
    print("Proposal written to", folder)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", type=Path, default=DATA_DIR / "wines.db")
    p.add_argument("--data", type=Path, default=DATA_DIR, help="folder with wines.csv and raw/")
    p.add_argument("--report-dir", type=Path, default=ARTIFACT_DIR / "audit")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="write the proposal, change nothing")
    mode.add_argument("--apply", action="store_true", help="back up, then apply it")
    args = p.parse_args(argv)
    if not args.db.exists():
        p.error(f"database not found: {args.db}")
    conn = sqlite3.connect(f"file:{args.db.as_posix()}" + ("" if args.apply else "?mode=ro"), uri=True)
    try:
        proposal = plan(conn, args.data)
        for k, n in sorted(proposal["stats"].items()):
            print(f"  {k}: {n:,}")
        print(f"To add: {len(proposal['add']):,}. To identify: {len(proposal['assign']):,}. "
              f"A re-import with the old importer would have changed: {dict(Counter(r['label'] for r in proposal['at_risk']))}")
        if args.dry_run:
            write_report(conn, proposal, args.report_dir)
            print("Dry run: the database was not changed.")
            return 0
        if store.is_migrated(conn) and not proposal["add"] and not proposal["assign"]:
            print("Nothing to do.")
            return 0
        write_report(conn, proposal, args.report_dir)
        before = conn.execute("SELECT COUNT(*) FROM wine_ratings").fetchone()[0]
        print("Backup:", backup_database(conn, args.db.parent / "processed"), flush=True)
        n = recover(conn, proposal)
        print(f"Added {n:,} ratings: {before:,} rows -> {conn.execute('SELECT COUNT(*) FROM wine_ratings').fetchone()[0]:,}")
    except RuntimeError as e:
        p.error(str(e))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
