"""Ratings: distinct reviews are never overwritten; imports are idempotent; averages count each review once."""

import json
import re
import sqlite3
from pathlib import Path

import pytest

from wine_recommender.ingestion.adapters import famous_wines, top100_json, vivino, wine_enthusiast
from wine_recommender.ingestion.core.db import WineDB
from wine_recommender.ingestion.core.models import Rating, Source, WineRecord
from wine_recommender.ingestion.dedupe import merge_wine
from wine_recommender.jobs import recover_ratings
from wine_recommender.ratings import store

SCHEMA = Path(store.__file__).parents[1] / "database" / "schema.sql"
WE, VV = "Wine Enthusiast", "Vivino"


def old_schema() -> str:
    """schema.sql as it was before the rating fix."""
    sql = SCHEMA.read_text(encoding="utf-8")
    sql = re.sub(r"VIRTUAL,\n    external_id.*?\n    review_hash.*?\n\);", "VIRTUAL\n);", sql, flags=re.S)
    sql = re.sub(r"-- One row per review\. \(A Vivino.*?IS NOT NULL;\n", "", sql, flags=re.S)
    return re.sub(r"-- Values a correction.*?rating_history\(rating_id\);\n", "", sql, flags=re.S)


@pytest.fixture
def db(tmp_path):
    with WineDB(tmp_path / "w.db", SCHEMA) as w:
        yield w


def rec(text, score, ext=None, reviewer="Roger Voss", vintage=2015, source=WE, count=None, scale=100, url=None, name="Cuvee"):
    return WineRecord(name=name, winery="Maison", country="France", region="Rhone", color="Red", vintages=[vintage] if vintage else [],
                      ratings=[Rating(score, scale, vintage, count, reviewer, source, url)],
                      sources=[Source(source, external_id=ext or text, url=url, tasting_note=text, vintage=vintage)])


def load(db, *recs):
    return db.ingest_many(list(recs))


def ratings(db, cols="score, reviewer, external_id"):
    return [tuple(r) for r in db.conn.execute(f"SELECT {cols} FROM wine_ratings ORDER BY rating_id")]


def history(db):
    return [tuple(r) for r in db.conn.execute("SELECT reason, score, rating_count FROM rating_history ORDER BY history_id")]


def average(conn):
    return tuple(conn.execute(f"SELECT AVG(score_pct), COUNT(*) FROM {store.unique_ratings(conn)} WHERE scale = 100").fetchone())


# ---------------------------------------------------------------- the bug
def test_two_reviews_by_one_critic_of_one_vintage_are_both_kept(db):
    load(db, rec("Ripe cherry.", 86, "a"), rec("Firm and dark.", 90, "b"))
    assert ratings(db) == [(86.0, "Roger Voss", "a"), (90.0, "Roger Voss", "b")]
    assert average(db.conn) == (88, 2)


def test_equal_scores_from_different_reviews_are_both_kept(db):
    load(db, rec("Ripe cherry.", 86, "a"), rec("Firm and dark.", 86, "b"))
    assert len(ratings(db)) == 2 and average(db.conn)[1] == 2


def test_two_reviews_merged_onto_one_wine_survive_a_reimport(db):
    """The 41: dedupe put two reviews in one slot; the old importer then overwrote the first."""
    a, b = rec("Ripe cherry.", 86, "a", name="Nouveau"), rec("Banana.", 87, "b", name="Nouveau Villages")
    load(db, a, b)
    one, two = [r[0] for r in db.conn.execute("SELECT wine_id FROM wines ORDER BY 1")]
    merge_wine(db.conn, one, two)
    db.conn.commit()
    db._load_caches()
    before = ratings(db, "*")
    load(db, a, b)
    assert ratings(db, "*") == before and history(db) == []


def test_imports_are_idempotent_in_any_order(db):
    recs = [rec("Ripe cherry.", 86, "a"), rec("Firm.", 90, "b"), rec("Ripe.", 88, "c", reviewer="Paul Gregutt"), rec("Old.", 80, "d", vintage=2010)]
    load(db, *recs)
    before = ratings(db, "*")
    load(db, *reversed(recs))
    load(db, *recs, *recs)
    assert ratings(db, "*") == before and history(db) == []


def test_critic_vintage_scale_source_and_provenance_are_kept(db):
    load(db, rec("Ripe.", 4.5, "a", scale=5, url="http://x", source="Mag", reviewer="Jane"), rec("Ripe!", 90, "b", vintage=None))
    got = db.conn.execute("""SELECT r.score, r.scale, v.vintage, r.reviewer, r.source, r.source_url, r.external_id, s.tasting_note FROM wine_ratings r
        JOIN wine_sources s ON s.source_name = r.source AND s.external_id = r.external_id
        LEFT JOIN wine_vintages v ON v.vintage_id = r.vintage_id ORDER BY r.rating_id""").fetchall()
    assert [tuple(r) for r in got] == [(4.5, 5.0, 2015, "Jane", "Mag", "http://x", "a", "Ripe."), (90.0, 100.0, None, "Roger Voss", WE, None, "b", "Ripe!")]


# ---------------------------------------------------------------- corrections, snapshots, conflicts
def test_correction_updates_and_keeps_the_old_score(db):
    load(db, rec("Ripe cherry.", 86, "a"))
    load(db, rec("Ripe  CHERRY", 88, "a"))
    assert ratings(db)[0][0] == 88 and history(db) == [("correction", 86.0, None)]


def test_corrected_critic_name_is_recorded(db):
    load(db, rec("Ripe cherry.", 86, "a", reviewer=WE))
    load(db, rec("Ripe cherry.", 86, "a"))
    assert ratings(db) == [(86.0, "Roger Voss", "a")]
    assert db.conn.execute("SELECT reviewer FROM rating_history").fetchone()[0] == WE


def test_reimporting_the_old_file_does_not_undo_a_correction(db):
    old, new = rec("Ripe cherry.", 86, "a"), rec("Ripe cherry.", 88, "a")
    load(db, old)
    load(db, new)
    for r in (old, new, old, new):
        load(db, r)
    assert ratings(db)[0][0] == 88 and len(history(db)) == 1


def test_different_review_under_a_reused_id_never_replaces_the_first(db):
    """Ids like '<file>#<rank>' can come to mean another review when a list is re-scraped."""
    load(db, rec("Ripe cherry.", 86, "list#1"))
    for _ in range(2):
        load(db, rec("A wholly different wine.", 99, "list#1"))
    assert ratings(db) == [(86.0, "Roger Voss", "list#1")]
    assert history(db) == [("conflict", 99.0, None)]


@pytest.mark.parametrize("change", [dict(text="A different review."), dict(vintage=2016), dict(text="Another.", score=99, reviewer="Jane")])
def test_conflict_under_a_reused_id_keeps_the_whole_incoming_review(db, change):
    """Including when the two reviews happen to share a score."""
    load(db, rec("Ripe cherry.", 86, "list#1"))
    new = {"text": "Ripe cherry.", "score": 86, "ext": "list#1", "url": "http://new", "vintage": 2015, "reviewer": "Roger Voss", **change}
    for _ in range(2):
        load(db, rec(**new))
    assert ratings(db) == [(86.0, "Roger Voss", "list#1")]
    got = [tuple(r) for r in db.conn.execute("SELECT reason, score, reviewer, vintage, source_url, review_text FROM rating_history")]
    assert got == [("conflict", new["score"], new["reviewer"], new["vintage"], "http://new", new["text"])]


@pytest.mark.parametrize("order", ["ab", "ba", "abab", "bbaa"])
def test_largest_community_average_wins_in_any_order(db, order):
    r = {"a": rec(None, 4.2, "7", "Vivino users", None, VV, 100, 5), "b": rec(None, 4.3, "7", "Vivino users", None, VV, 150, 5)}
    load(db, *(r[o] for o in order))
    assert ratings(db, "score, rating_count") == [(4.3, 150)]


@pytest.mark.parametrize("notes", [(None, "Note."), ("Note.", None), ("Note.", "Other note.")])
def test_community_average_is_stable_whatever_note_comes_with_it(db, notes):
    for n in notes:
        load(db, rec(n, 4.2, "7", "Vivino users", None, VV, 100, 5))
    assert ratings(db, "score, review_hash") == [(4.2, None)] and history(db) == []


def test_text_arriving_later_is_fingerprinted(db):
    load(db, rec(None, 86, "a"))
    load(db, rec("Ripe.", 86, "a"))
    assert ratings(db, "review_hash") == [(store.review_hash("Ripe."),)] and history(db) == []


def test_newer_community_average_updates_with_history(db):
    load(db, rec(None, 4.2, "7", "Vivino users", None, VV, 100, 5))
    load(db, rec(None, 4.3, "7", "Vivino users", None, VV, 150, 5))
    assert ratings(db, "score, rating_count") == [(4.3, 150)] and history(db) == [("snapshot", 4.2, 100)]


def test_two_datasets_with_the_same_id_do_not_flip_flop(db):
    a, b = (rec(None, 4.2, "7", "Vivino users", None, VV, n, 5) for n in (100, 150))
    for r in (a, b, a, b, a):
        load(db, r)
    assert ratings(db, "score, rating_count") == [(4.2, 150)] and len(history(db)) == 1


def test_one_id_may_cover_several_vintages(db):
    load(db, *(rec(None, 4.0, "7", "Vivino users", y, VV, 10, 5) for y in (2014, 2015)))
    assert len(ratings(db)) == 2


def test_rating_without_a_review_id_is_never_guessed_to_be_another(db):
    c = db.conn
    w = c.execute("INSERT INTO wines (name) VALUES ('x')").lastrowid
    put = lambda s: store.add_rating(c, w, None, Rating(s, 100, None, None, "J", "Mag"))
    assert [put(90), put(90), put(91), put(90)] == ["new", "duplicate", "new", "duplicate"]


def test_row_from_before_review_ids_is_adopted_not_duplicated(db):
    load(db, rec("Ripe cherry.", 86, "a"))
    db.conn.execute("UPDATE wine_ratings SET external_id = NULL, review_hash = NULL")
    load(db, rec("Ripe cherry.", 86, "a"))
    assert ratings(db) == [(86.0, "Roger Voss", "a")]


# ---------------------------------------------------------------- aggregates
def test_republished_review_is_kept_but_counted_once(db):
    load(db, rec("Great.", 98, "value#1", url="http://a"), rec("great", 98, "world#26", url="http://b"), rec("Other.", 90, "c"))
    assert len(ratings(db)) == 3 and average(db.conn) == (94, 2)


@pytest.mark.parametrize("change", [dict(score=97), dict(reviewer="Jane"), dict(vintage=2016), dict(text="Other words.")])
def test_only_identical_reviews_collapse(db, change):
    load(db, rec("Great.", 98, "a"), rec(**{"text": "Great.", "score": 98, "ext": "b", **change}))
    assert average(db.conn)[1] == 2


def test_ratings_without_text_are_never_collapsed(db):
    load(db, *(rec(None, 90, e) for e in "ab"))
    assert average(db.conn)[1] == 2


def test_repository_aggregates_count_each_review_once(db, tmp_path, monkeypatch):
    from wine_recommender.database import connection, repository
    load(db, rec("Great.", 98, "a"), rec("great!", 98, "b"), rec("Other.", 90, "c"))
    db.conn.execute("INSERT INTO wine_prices (wine_id, price, currency, price_type, source_name) VALUES (1, 20, 'USD', 'review', 'Wine Enthusiast')")
    db.conn.execute("INSERT INTO foods VALUES (1, 'Beef', 'Meat')")
    db.conn.execute("INSERT INTO wine_pairings VALUES (1, 1, 'x')")
    db.conn.commit()
    monkeypatch.setattr(connection, "DATABASE_PATH", tmp_path / "w.db")
    monkeypatch.setattr(repository, "DATABASE_PATH", tmp_path / "w.db")
    f = repository.get_wine_features().iloc[0]
    assert (f.critic_score, f.n_critic_reviews) == (94, 2)
    # A ranking, deliberately unchanged here: it still averages every row.
    assert tuple(repository.get_wines_for_food("Beef").loc[0, ["score_pct", "n_critic_reviews"]]) == (95.3, 3)
    db.conn.execute("INSERT INTO rating_history (rating_id, reason, score, scale, recorded_at) VALUES (1, 'conflict', 1, 100, 'x')")
    db.conn.commit()
    assert repository.delete_wine(1)


def test_user_rating_average_refresh_still_works(db):
    load(db, rec("Great.", 98, "a"))
    db.conn.execute("INSERT INTO user_ratings (source, user_id, wine_id, score, scale) VALUES ('X-Wines','u',1,4,5),('X-Wines','v',1,5,5)")
    for _ in range(2):
        db.refresh_user_rating_averages("X-Wines")
    assert ratings(db, "source, score, rating_count") == [(WE, 98.0, None), ("X-Wines users", 4.5, 2)]


# ---------------------------------------------------------------- every adapter, end to end
WE_CSV = """country,description,points,price,title,variety,winery,taster_name
France,Ripe cherry.,86,,Maison 2012 Nouveau (Beaujolais),Gamay,Maison,Roger Voss
France,Firm and dark.,90,,Maison 2012 Nouveau (Beaujolais),Gamay,Maison,Roger Voss
France,Ripe cherry.,86,,Maison 2012 Nouveau (Beaujolais),Gamay,Maison,Roger Voss
France,Light.,84,,Maison 2012 Nouveau (Beaujolais),Gamay,Maison,
"""
VIVINO_CSV = """wine_id,vintage_id,full_name,wine_name,winery_name,vintage_year,rating,ratings_count,wine_type,region,country
1,,Bodega Miros,Miros,Bodega,,4.2,1857,Red,Ribera,Spain
1,11,Bodega Miros 2019,Miros,Bodega,2019,4.1,50,Red,Ribera,Spain
"""


@pytest.fixture
def files(tmp_path):
    d = tmp_path / "data"
    for p in ("raw/top100json", "raw/vivino", "raw/famous_wines"):
        (d / p).mkdir(parents=True)
    (d / "wines.csv").write_text(WE_CSV, encoding="utf-8")
    js = lambda rank, title, note, score: dict(rank=rank, title=title, score=score, vintage=2023, tasting_note=note, color="Red", country="France",
                                               source_name="James Suckling", source_url="http://js/l")
    for name in ("2023_a", "2023_b"):
        (d / f"raw/top100json/{name}.json").write_text(json.dumps([js(1, "Muré Riesling 2023", "Dry star.", 98)]), encoding="utf-8")
    (d / "raw/vivino/vivino_wines_2026.csv").write_text(VIVINO_CSV, encoding="utf-8")
    (d / "raw/famous_wines/data.csv").write_text(
        'name,winery,wine_type,region,country,average_rating,ratings_count,taste_profile,food_pairings,grape_varieties,wineId,vintage,vivino_url\n'
        'Miros,Bodega,Red,Ribera,Spain,4.2,1900,{},[],[],1,,http://v/w/1\n', encoding="utf-8")
    return d


def import_all(w, d):
    w.ingest_many(wine_enthusiast.read_records(d / "wines.csv"))
    for f in sorted((d / "raw/top100json").glob("*.json")):
        w.ingest_many(top100_json.read_records(f))
    w.ingest_many(vivino.read_records(d / "raw/vivino/vivino_wines_2026.csv"))
    w.ingest_many(famous_wines.read_records(d / "raw/famous_wines/data.csv"))


def test_every_adapter_is_idempotent_and_keeps_distinct_ratings(tmp_path, files):
    with WineDB(tmp_path / "a.db", SCHEMA) as w:
        import_all(w, files)
        first = list(w.conn.iterdump())
        assert sorted(ratings(w, "source, score, rating_count"), key=str) == sorted([
            (WE, 86.0, None), (WE, 90.0, None), (WE, 84.0, None), ("James Suckling", 98.0, None), ("James Suckling", 98.0, None),
            (VV, 4.2, 1900), (VV, 4.1, 50)], key=str)
        assert average(w.conn)[1] == 4  # the list reprint counts once
        import_all(w, files)
        assert list(w.conn.iterdump()) == first
        assert w.conn.execute("SELECT COUNT(*) FROM wine_ratings WHERE external_id IS NULL").fetchone()[0] == 0


# ---------------------------------------------------------------- recovery
@pytest.fixture
def lossy(tmp_path, files):
    """The database the old importer would have left: old schema, last review of each slot only."""
    path = tmp_path / "lossy.db"
    with WineDB(tmp_path / "full.db", SCHEMA) as w:
        import_all(w, files)
    c = sqlite3.connect(path)
    c.executescript(old_schema())
    c.execute("ATTACH ? AS f", (str(tmp_path / "full.db"),))
    for (t,) in c.execute("SELECT name FROM f.sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' AND name <> 'rating_history'").fetchall():
        cols = ", ".join(r[1] for r in c.execute(f"PRAGMA main.table_info({t})"))
        c.execute(f"INSERT INTO main.{t} ({cols}) SELECT {cols} FROM f.{t}")
    c.execute("DELETE FROM wine_ratings WHERE rating_id NOT IN (SELECT MAX(rating_id) FROM wine_ratings GROUP BY wine_id, vintage_id, source, reviewer, source_url)")
    c.commit()
    c.execute("DETACH f")
    yield c
    c.close()


def originals(c):
    return c.execute(f"SELECT {store.ORIGINAL} FROM wine_ratings ORDER BY rating_id").fetchall()


def others(c):
    return [s for s in c.iterdump() if "wine_ratings" not in s and "rating_history" not in s]


def test_old_schema_helper_is_really_old():
    c = sqlite3.connect(":memory:")
    c.executescript(old_schema())
    assert not store.is_migrated(c) and store.unique_ratings(c) == "wine_ratings"


def test_recovery_restores_collapsed_reviews_and_nothing_else(lossy, files):
    before, rest = originals(lossy), others(lossy)
    p = recover_ratings.plan(lossy, files)
    assert sorted((a["source"], a["score"]) for a in p["add"]) == [("James Suckling", 98.0), (WE, 86.0)]
    assert recover_ratings.recover(lossy, p) == 2
    after = originals(lossy)
    assert after[:len(before)] == before and len(after) == len(before) + 2
    assert others(lossy) == rest
    assert lossy.execute("SELECT COUNT(*) FROM wine_ratings WHERE external_id IS NULL").fetchone()[0] == 0


def test_recovered_rows_match_their_review(lossy, files):
    recover_ratings.recover(lossy, recover_ratings.plan(lossy, files))
    rows = lossy.execute("""SELECT r.score, r.reviewer, s.tasting_note, r.wine_id = s.wine_id, r.vintage_id IS s.vintage_id, r.review_hash
        FROM wine_ratings r JOIN wine_sources s ON s.source_name = r.source AND s.external_id = r.external_id WHERE r.source = ?""", (WE,)).fetchall()
    want = {"Ripe cherry.": (86.0, "Roger Voss"), "Firm and dark.": (90.0, "Roger Voss"), "Light.": (84.0, WE)}
    assert {n: (s, who) for s, who, n, *_ in rows} == want
    assert all(w and v and h == store.review_hash(n) for _, _, n, w, v, h in rows)


def test_recovery_is_idempotent_and_agrees_with_the_importer(lossy, files, tmp_path):
    recover_ratings.recover(lossy, recover_ratings.plan(lossy, files))
    dump = list(lossy.iterdump())
    p = recover_ratings.plan(lossy, files)
    assert p["add"] == [] and p["assign"] == [] and recover_ratings.recover(lossy, p) == 0
    assert list(lossy.iterdump()) == dump
    with WineDB(tmp_path / "lossy.db") as w:
        import_all(w, files)
        assert list(w.conn.iterdump()) == dump


def test_recovery_does_not_inflate_averages(lossy, files):
    recover_ratings.recover(lossy, recover_ratings.plan(lossy, files))
    assert average(lossy)[1] == 4


def test_community_averages_are_identified_but_not_added(lossy, files):
    lossy.execute("DELETE FROM wine_ratings WHERE source = ? AND vintage_id IS NOT NULL", (VV,))
    lossy.commit()
    p = recover_ratings.plan(lossy, files)
    assert not any(a["source"] == VV for a in p["add"])
    assert p["stats"]["Vivino: community average without a row (not added)"] == 2  # the 2019, and the older 1,857


def test_recovery_skips_reviews_the_database_does_not_hold(lossy, files):
    lossy.execute("DELETE FROM wine_sources WHERE tasting_note = 'Ripe cherry.'")
    lossy.commit()
    p = recover_ratings.plan(lossy, files)
    assert not any(a["text"] == "Ripe cherry." for a in p["add"])


def test_recovery_skips_missing_files(lossy, files):
    (files / "wines.csv").unlink()
    p = recover_ratings.plan(lossy, files)
    assert p["stats"][f"{WE}: files not found, skipped"] == 1
    assert {a["source"] for a in p["add"]} == {"James Suckling"}


@pytest.mark.parametrize("sql", ["UPDATE wine_ratings SET score = 1", "UPDATE wines SET name = 'x'", "DELETE FROM wine_ratings", "DROP TABLE wines"])
def test_recovery_cannot_write_anything_else(lossy, files, monkeypatch, sql):
    p, dump = recover_ratings.plan(lossy, files), list(lossy.iterdump())
    monkeypatch.setattr(store, "add_rating", lambda conn, *a: conn.execute(sql))
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        recover_ratings.recover(lossy, p)
    assert list(lossy.iterdump()) == dump and not store.is_migrated(lossy)


def test_recovery_rolls_back_on_an_unexpected_result(lossy, files):
    p, dump = recover_ratings.plan(lossy, files), list(lossy.iterdump())
    p["add"] = p["add"] + p["add"][:1]
    with pytest.raises(RuntimeError, match="rolled back"):
        recover_ratings.recover(lossy, p)
    assert list(lossy.iterdump()) == dump


def test_importer_refuses_an_unrecovered_database(lossy, tmp_path):
    with pytest.raises(RuntimeError, match="recover_ratings"):
        WineDB(tmp_path / "lossy.db")


def test_command_needs_an_explicit_mode_and_backs_up(lossy, files, tmp_path):
    lossy.close()
    path = tmp_path / "lossy.db"
    args = ["--db", str(path), "--data", str(files), "--report-dir", str(tmp_path / "r")]
    before = path.read_bytes()
    with pytest.raises(SystemExit):
        recover_ratings.main(args)
    assert recover_ratings.main([*args, "--dry-run"]) == 0
    assert path.read_bytes() == before
    assert "Ripe cherry." in (tmp_path / "r" / "ratings_to_add.csv").read_text(encoding="utf-8-sig")
    assert recover_ratings.main([*args, "--apply"]) == 0
    b = sqlite3.connect(next((tmp_path / "processed").glob("wines_before_rating_recovery_*.db")))
    assert not store.is_migrated(b)
    b.close()
    done = path.read_bytes()
    assert recover_ratings.main([*args, "--apply"]) == 0
    assert path.read_bytes() == done


def test_new_and_migrated_schemas_agree(lossy, db):
    lossy.execute("BEGIN")
    store.migrate(lossy)
    shape = lambda c: {(r[1], r[2]) for t in ("wine_ratings", "rating_history") for r in c.execute(f"PRAGMA table_info({t})")}
    index = lambda c: {n for (n,) in c.execute("SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE '%rating%' AND sql IS NOT NULL")}
    assert shape(lossy) == {tuple(x) for x in shape(db.conn)} and index(lossy) == index(db.conn)


def test_unrecovered_database_can_still_be_read(lossy):
    assert average(lossy)[1] == 3


def test_same_size_community_average_with_another_score_is_a_conflict(db):
    for score in (4.2, 4.3, 4.3):
        load(db, rec(None, score, "7", "Vivino users", None, VV, 100, 5))
    assert ratings(db, "score") == [(4.2,)] and history(db) == [("conflict", 4.3, 100)]


def test_new_score_without_its_text_is_not_assumed_to_be_a_correction(db):
    load(db, rec("Ripe cherry.", 86, "a"))
    load(db, rec(None, 88, "a"))
    assert ratings(db)[0][0] == 86 and history(db) == [("conflict", 88.0, None)]


@pytest.mark.parametrize("repeat_first, survivor", [(False, "Firm and dark."), (True, "Ripe cherry.")])
def test_stored_row_is_matched_to_the_last_review_the_old_importer_saw(lossy, files, repeat_first, survivor):
    """Equal scores cannot tell two reviews apart; file order can (a repeated review counts as last)."""
    rows = WE_CSV.replace("Firm and dark.,90", "Firm and dark.,86").splitlines()
    rows = rows[:4] if repeat_first else rows[:3]
    (files / "wines.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    slot = "source = ? AND reviewer = 'Roger Voss'"
    lossy.execute(f"UPDATE wine_ratings SET score = 86 WHERE {slot}", (WE,))
    lossy.commit()
    p = recover_ratings.plan(lossy, files)
    rid = lossy.execute(f"SELECT rating_id FROM wine_ratings WHERE {slot}", (WE,)).fetchone()[0]
    assert [h for i, _, h in p["assign"] if i == rid] == [store.review_hash(survivor)]
