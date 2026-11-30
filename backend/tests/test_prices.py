"""Prices: classification, migration, validation, presentation and effect on ranking."""

import datetime as dt
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wine_recommender.ingestion.core.db import WineDB
from wine_recommender.ingestion.core.models import Price, Source, WineRecord
from wine_recommender.jobs import import_prices, validate_prices
from wine_recommender.pricing import rules, store
from wine_recommender.recommend import flavor_profiles as fpm

TODAY = dt.date(2026, 11, 30)
SCHEMA = Path(store.__file__).parents[1] / "database" / "schema.sql"
WE, JS, WI = "Wine Enthusiast", "James Suckling", "Wine Information (Kaggle)"


# ---------------------------------------------------------------- helpers
def old_schema() -> str:
    """schema.sql as it was before the price update."""
    sql = SCHEMA.read_text(encoding="utf-8")
    sql = re.sub(r"-- Suspicious prices.*?\n\);\n", "", sql, flags=re.S)
    return re.sub(r"    observed_at TEXT,\n    -- review.*?\n\);", "    observed_at TEXT\n);", sql, flags=re.S)


@pytest.fixture
def old_db(tmp_path):
    path = tmp_path / "old.db"
    c = sqlite3.connect(path, isolation_level=None)
    c.executescript(old_schema())
    c.executescript(f"""
        INSERT INTO wines (wine_id, name) VALUES (1,'A'),(2,'B'),(3,'C'),(4,'D');
        INSERT INTO wine_vintages VALUES (10,1,2015),(20,2,2023);
        INSERT INTO wine_sources (wine_id, vintage_id, source_name, source_url) VALUES
          (1,10,'{WE}',NULL),(2,20,'{JS}','http://js/list'),(3,NULL,'{WI}',NULL);
        INSERT INTO wine_prices (price_id, wine_id, vintage_id, price, currency, source_url) VALUES
          (1,1,10,22.5,'USD',NULL),(2,2,20,97,'USD','http://js/list'),(3,3,NULL,50000,'KRW',NULL),(4,4,NULL,15,'USD',NULL);""")
    yield c
    c.close()


@pytest.fixture
def db(tmp_path):
    c = sqlite3.connect(tmp_path / "new.db")
    c.execute("PRAGMA foreign_keys = ON")
    c.executescript(SCHEMA.read_text(encoding="utf-8"))
    c.execute("INSERT INTO wines (wine_id, name) VALUES (1, 'A'), (2, 'B')")
    c.commit()
    yield c
    c.close()


def rows(*prices, **common):
    base = dict(wine_id=1, vintage=2014.0, price=20.0, currency="USD", bottle_ml=None, price_type="review", retailer=None,
                source_name=WE, source_url=None, observed_at=None, country="France", varietal="Syrah", color="Red",
                style=None, title="Maison Cuvee")
    out = [{**base, **common, **(p if isinstance(p, dict) else {"price": float(p)}), "price_id": i}
           for i, p in enumerate(prices, 1)]
    df = pd.DataFrame(out)[rules.ROW_COLS]
    return df.astype({"vintage": float, "bottle_ml": float})


def flagged(df, rule):
    f = rules.validate(df, TODAY)
    return set(f.price_id[f.rule == rule])


def summary(df, decisions=None):
    f = rules.apply_decisions(rules.validate(df, TODAY), decisions or {})
    return rules.summarize(df, f).loc[1]


RETAIL = dict(price_type="retail", retailer="Shop", observed_at="2026-11-20", bottle_ml=750, source_url="https://shop/x", vintage=2024.0)


# ---------------------------------------------------------------- migration
def test_migration_classifies_only_what_is_proven(old_db):
    store.migrate(old_db)
    got = dict((i, (t, s)) for i, t, s in old_db.execute("SELECT price_id, price_type, source_name FROM wine_prices"))
    assert got == {1: ("review", WE), 2: ("critic_average", JS), 3: ("catalog", WI), 4: ("unknown", None)}


def test_migration_preserves_values_and_invents_nothing(old_db):
    before = old_db.execute(f"SELECT {store.ORIGINAL} FROM wine_prices").fetchall()
    store.migrate(old_db)
    assert old_db.execute(f"SELECT {store.ORIGINAL} FROM wine_prices").fetchall() == before
    assert old_db.execute("SELECT COUNT(*) FROM wine_prices WHERE observed_at IS NOT NULL OR retailer IS NOT NULL "
                          "OR bottle_ml IS NOT NULL OR price_type = 'retail'").fetchone()[0] == 0


def test_migration_is_idempotent(old_db):
    store.migrate(old_db)
    dump = list(old_db.iterdump())
    assert store.migrate(old_db)["added"] == []
    assert list(old_db.iterdump()) == dump


def test_migration_rolls_back_if_a_price_would_change(old_db, monkeypatch):
    monkeypatch.setattr(store, "BACKFILL", ["UPDATE wine_prices SET price = price + 1"])
    with pytest.raises(RuntimeError, match="rolled back"):
        store.migrate(old_db)
    assert not store.is_migrated(old_db)
    assert old_db.execute("SELECT SUM(price) FROM wine_prices").fetchone()[0] == 50134.5


def test_backup_copies_every_price(old_db, tmp_path):
    path = store.backup_prices(old_db, tmp_path / "bk")
    b = sqlite3.connect(path)
    assert store.checksum(b) == store.checksum(old_db)
    b.close()


def test_new_schema_matches_migrated_schema(old_db, db):
    store.migrate(old_db)
    assert store.columns(old_db) == store.columns(db)
    assert store.is_migrated(db)


def test_unmigrated_database_is_refused_with_instructions(old_db):
    with pytest.raises(RuntimeError, match="store migrate"):
        store.load_rows(old_db)


# ---------------------------------------------------------------- recording
def test_different_price_never_overwrites(db):
    assert store.add_price(db, 1, None, 20.0, "USD", "review", WE)[1]
    assert store.add_price(db, 1, None, 25.0, "USD", "review", WE)[1]
    assert not store.add_price(db, 1, None, 20.0, "USD", "review", WE)[1]
    assert [p for (p,) in db.execute("SELECT price FROM wine_prices ORDER BY 1")] == [20.0, 25.0]


def test_unrecorded_bottle_size_is_filled_not_duplicated(db):
    pid, _ = store.add_price(db, 1, None, 50000.0, "KRW", "catalog", WI)
    assert store.add_price(db, 1, None, 50000.0, "KRW", "catalog", WI, bottle_ml=750) == (pid, False)
    assert db.execute("SELECT bottle_ml FROM wine_prices").fetchall() == [(750,)]


def test_ingestion_keeps_both_prices_and_reimport_adds_nothing(tmp_path):
    path = tmp_path / "i.db"
    def rec(price):
        return WineRecord(name="Cuvee", winery="Maison", country="France", region="Rhone", color="Red", vintages=[2015],
                          prices=[Price(price, "USD", 2015, price_type="review", source_name=WE)],
                          sources=[Source(WE, external_id=str(price), vintage=2015)])
    with WineDB(path, SCHEMA) as w:
        for p in (20, 24, 20, 24):
            w.ingest_many([rec(p)])
        got = [tuple(r) for r in w.conn.execute("SELECT price, price_type, source_name, observed_at FROM wine_prices ORDER BY 1")]
    assert got == [(20.0, "review", WE, None), (24.0, "review", WE, None)]


def test_adapters_label_prices_as_historical(tmp_path):
    from wine_recommender.ingestion.adapters import top100_json, wine_enthusiast, wine_info
    we = tmp_path / "wines.csv"
    we.write_text("country,description,points,price,title,variety,winery\nFrance,Nice.,90,20,M 2015 X,Syrah,M\n", encoding="utf-8")
    js = tmp_path / "a.json"
    js.write_text('[{"rank":1,"title":"M X 2023","score":95,"price":40,"currency":"USD","vintage":2023,"source_name":"James Suckling","source_url":"http://js"}]', encoding="utf-8")
    wi = tmp_path / "w.csv"
    wi.write_text("id,name,producer,nation,type,price,year,ml\n1,X,M,France,Red,50000,2015,750\n", encoding="utf-8")
    got = [next(iter(a.read_records(p))).prices[0] for a, p in ((wine_enthusiast, we), (top100_json, js), (wine_info, wi))]
    assert [p.price_type for p in got] == ["review", "critic_average", "catalog"]
    assert [p.bottle_ml for p in got] == [None, None, 750]
    assert all(p.observed_at is None and p.retailer is None for p in got)


GOOD = dict(wine_id=1, price=24.0, currency="USD", retailer="Shop", observed_at="2026-11-20", bottle_ml=750, source_url="https://shop/x")


def test_record_retail_price_stores_every_field(db):
    pid, new = store.record_retail_price(db, **GOOD, vintage=2024, today=TODAY)
    assert new
    assert db.execute("SELECT price_type, price, currency, retailer, observed_at, bottle_ml, source_url FROM wine_prices "
                      "WHERE price_id = ?", (pid,)).fetchone() == ("retail", 24.0, "USD", "Shop", "2026-11-20", 750, "https://shop/x")


@pytest.mark.parametrize("field,bad", [("price", 0), ("price", -5), ("price", float("nan")), ("currency", "$"), ("currency", "usd"),
    ("retailer", ""), ("retailer", None), ("observed_at", None), ("observed_at", "11/20/2026"), ("observed_at", "2026-13-01"),
    ("observed_at", "2027-01-01"), ("bottle_ml", None), ("bottle_ml", 0), ("source_url", None), ("source_url", "shop.com"), ("wine_id", 99)])
def test_incomplete_or_invalid_retail_price_is_refused(db, field, bad):
    with pytest.raises(ValueError):
        store.record_retail_price(db, **{**GOOD, field: bad}, vintage=2024, today=TODAY)
    assert db.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0] == 0
    assert db.execute("SELECT COUNT(*) FROM wine_vintages").fetchone()[0] == 0


def test_price_history_is_kept(db):
    for day, price in (("2026-10-01", 22.0), ("2026-11-20", 24.0), ("2026-11-20", 24.0)):
        store.record_retail_price(db, **{**GOOD, "observed_at": day, "price": price}, today=TODAY)
    assert db.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0] == 2


def csv_file(tmp_path, *lines):
    p = tmp_path / "p.csv"
    p.write_text("\n".join(("wine_id,price,currency,retailer,observed_at,bottle_ml,source_url", *lines)), encoding="utf-8")
    return p


def test_csv_import_is_all_or_nothing(db, tmp_path):
    good, bad = "1,24,USD,Shop,2026-11-20,750,https://shop/x", "2,30,USD,,2026-11-20,750,https://shop/y"
    with pytest.raises(ValueError, match="line 3: retailer"):
        import_prices.load(db, csv_file(tmp_path, good, bad), today=TODAY)
    assert db.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0] == 0
    assert import_prices.load(db, csv_file(tmp_path, good), dry_run=True, today=TODAY) == (1, 0)
    assert db.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0] == 0
    assert import_prices.load(db, csv_file(tmp_path, good), today=TODAY) == (1, 0)
    assert import_prices.load(db, csv_file(tmp_path, good), today=TODAY) == (0, 1)


# ---------------------------------------------------------------- validation
def test_vintage_typed_as_price_is_an_error():
    df = rows(28, dict(price=2013.0, vintage=2013.0))
    assert flagged(df, "year_as_price") == {2}
    assert not flagged(df, "price_conflict")
    s = summary(df)
    assert (s.hist_price_usd, s.hist_high_usd, s.hist_status) == (28, 28, "reliable")


def test_legitimate_expensive_wine_keeps_its_price():
    cheap = [dict(price=20.0 + i % 5, wine_id=100 + i) for i in range(60)]
    df = rows(dict(price=2000.0, vintage=2011.0), dict(price=2500.0, vintage=2010.0), *cheap)
    f = rules.validate(df, TODAY)
    assert set(f[f.price_id <= 2].severity) == {"info"}
    assert set(f[f.price_id <= 2].rule) == {"peer_outlier"}
    s = summary(df)
    assert s.hist_status == "reliable" and s.hist_price_usd == 2250


def test_lone_price_equal_to_vintage_needs_review_but_is_kept():
    df = rows(dict(price=2013.0, vintage=2013.0))
    assert flagged(df, "price_equals_vintage") == {1} and not flagged(df, "year_as_price")
    assert summary(df).hist_status == "conflicting"


@pytest.mark.parametrize("prices,expected", [((20, 39.9), set()), ((20, 40), {1, 2}), ((20, 21, 22, 90), {4}),
                                            ((5, 20, 21, 22), {1}), ((10, 15, 21), {1, 3}), ((20,), set())])
def test_conflicting_prices(prices, expected):
    assert flagged(rows(*prices), "price_conflict") == expected


def test_different_wines_and_currencies_never_conflict():
    assert not flagged(rows(20, dict(price=90.0, wine_id=2), dict(price=50000.0, currency="KRW")), "price_conflict")


def test_bottle_size_is_compared_per_750ml():
    df = rows(dict(price=20.0, bottle_ml=750), dict(price=40.0, bottle_ml=1500))
    assert not flagged(df, "price_conflict")
    assert summary(df).hist_price_usd == 20  # the magnum never enters the 750 ml estimate


@pytest.mark.parametrize("bad,rule", [(dict(price=0.0), "non_positive"), (dict(price=np.nan), "non_positive"),
    (dict(currency="$"), "invalid_currency"), (dict(bottle_ml=0), "invalid_bottle_size"),
    (dict(observed_at="soon"), "invalid_date"), (dict(observed_at="2027-01-01"), "invalid_date")])
def test_unusable_values(bad, rule):
    assert flagged(rows(bad), rule) == {1}


def test_other_flags():
    assert flagged(rows(dict(observed_at="2010-01-01", vintage=2014.0)), "observed_before_vintage") == {1}
    assert flagged(rows(20, 20), "duplicate") == {2}
    assert flagged(rows({**RETAIL, "retailer": None}), "incomplete_retail") == {1}


def test_retail_price_does_not_conflict_with_history():
    assert not flagged(rows(20, {**RETAIL, "price": 60.0}), "price_conflict")


def test_no_prices_at_all():
    empty = rows(20).iloc[:0]
    f = rules.validate(empty, TODAY)
    assert f.empty and rules.summarize(empty, f).empty


def test_decisions():
    df = rows(20, 90)
    assert summary(df).hist_status == "conflicting"
    assert summary(df, {(1, "price_conflict"): "dismissed", (2, "price_conflict"): "dismissed"}).hist_status == "reliable"
    s = summary(df, {(1, "price_conflict"): "dismissed", (2, "price_conflict"): "confirmed"})
    assert (s.hist_price_usd, s.hist_status) == (20, "reliable")


def test_stored_flags_keep_decisions_and_never_touch_prices(db):
    for p in (20.0, 90.0):
        store.add_price(db, 1, None, p, "USD", "review", WE)
    before = store.checksum(db)
    flags = rules.validate(store.load_rows(db), TODAY)
    store.save_flags(db, flags, TODAY)
    store.decide(db, 1, "price_conflict", "dismissed", "checked")
    store.save_flags(db, flags, TODAY)
    status = "SELECT price_id, status FROM price_flags WHERE rule = 'price_conflict' ORDER BY 1"
    assert db.execute(status).fetchall() == [(1, "dismissed"), (2, "open")]
    store.save_flags(db, flags.iloc[:0], TODAY)
    assert db.execute(status).fetchall() == [(1, "dismissed"), (2, "cleared")]
    store.save_flags(db, flags, TODAY)
    assert db.execute(status).fetchall() == [(1, "dismissed"), (2, "open")]
    assert store.checksum(db) == before
    with pytest.raises(ValueError):
        store.decide(db, 1, "no_such_rule", "dismissed", "x")


def test_validator_command_is_read_only_by_default(db, tmp_path):
    store.add_price(db, 1, None, 20.0, "USD", "review", WE)
    db.commit()
    path = tmp_path / "new.db"
    before = path.read_bytes()
    assert validate_prices.main(["--db", str(path), "--out", str(tmp_path / "f.csv")]) == 0
    assert path.read_bytes() == before
    assert validate_prices.main(["--db", str(path), "--out", str(tmp_path / "f.csv"), "--save"]) == 0


# ---------------------------------------------------------------- presentation
def info(*prices, today=TODAY, **kw):
    return rules.price_info(summary(rows(*prices, **kw)), today)


def test_historical_price_is_never_presented_as_current():
    for prices in ((20,), (20, 21), (20, 90)):
        i = info(*prices)
        assert not i["is_current"] and i["current"] is None
        assert i["text"].startswith("Past price") and "not current" in i["text"]


def test_historical_text():
    assert info(20)["text"] == "Past price about $20 (2014 vintage; 750 ml assumed; not current)"
    assert info(dict(price=20.0, vintage=2006.0), dict(price=25.0, vintage=2016.0))["text"] == \
        "Past price about $22.50 (2006-2016 vintages; 750 ml assumed; not current)"
    assert info(20, 90)["text"] == "Past prices conflict, $20-$90 (2014 vintage; 750 ml assumed; not current)"
    assert info(dict(price=20.0, vintage=np.nan))["text"] == "Past price about $20 (vintage unknown; 750 ml assumed; not current)"
    assert info(0)["text"] == "No reliable price on record"


def test_wine_without_any_price():
    m = pd.Series({c: np.nan for c in rules.PRICE_COLS})
    assert rules.price_info(m, TODAY) == {"text": "No price on record", "is_current": False, "current": None, "historical": None}


def test_non_usd_history_is_not_shown_or_converted():
    df = rows(50000, currency="KRW", price_type="catalog")
    assert 1 not in rules.summarize(df, rules.validate(df, TODAY)).index


def test_verified_retail_price_is_current_with_its_evidence():
    i = info(20, {**RETAIL, "price": 24.99})
    assert i["is_current"] and i["text"] == "Current price $24.99 at Shop, seen 2026-11-20 (750 ml, 2024 vintage)"
    assert i["historical"]["typical_usd"] == 20


@pytest.mark.parametrize("missing", ["retailer", "observed_at", "bottle_ml", "source_url"])
def test_incomplete_retail_price_is_not_current(missing):
    assert not info(20, {**RETAIL, missing: None})["is_current"]


def test_retail_price_expires():
    m = summary(rows(20, RETAIL))
    seen = dt.date(2026, 11, 20)
    last = seen + dt.timedelta(days=rules.MAX_AGE_DAYS)
    assert rules.price_info(m, last)["is_current"]
    late = rules.price_info(m, last + dt.timedelta(days=1))
    assert not late["is_current"] and late["text"].startswith("Past price")
    assert not rules.price_info(m, seen - dt.timedelta(days=1))["is_current"]


def test_latest_retail_price_wins():
    i = info({**RETAIL, "observed_at": "2026-11-25", "price": 30.0}, {**RETAIL, "observed_at": "2026-11-01", "price": 25.0})
    assert i["current"]["amount"] == 30


def test_date_parsing():
    assert rules.parse_date("2026-11-20") == rules.parse_date("2026-11-20T10:00:00Z") == dt.date(2026, 11, 20)
    assert all(rules.parse_date(v) is None for v in ("", None, np.nan, "2026", "20/11/2026", "2026-02-30", "2026-11-20x"))


# ---------------------------------------------------------------- filters and ranking
def meta(**cols):
    n = len(next(iter(cols.values())))
    return pd.DataFrame({c: cols.get(c, [None if c.startswith("retail") or c == "hist_status" else np.nan] * n) for c in rules.PRICE_COLS})


def test_filters_use_current_then_reliable_history_only():
    df = pd.concat([rows(20), rows(20, 90, wine_id=2).assign(price_id=[11, 12]),
                    rows(20, RETAIL, wine_id=3).assign(price_id=[21, 22], price=[20.0, 35.0])])
    s = rules.summarize(df, rules.validate(df, TODAY))
    np.testing.assert_array_equal(rules.filter_prices(s, TODAY), [20, np.nan, 35])
    np.testing.assert_array_equal(rules.filter_prices(s, TODAY + dt.timedelta(days=365)), [20, np.nan, 20])


def profiles(**cols):
    """Six red wines (1-3 local to each other, 4-6 not) with the given price columns."""
    rng, n = np.random.default_rng(0), 6
    v = np.abs(rng.normal(size=(n, 5))).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    m = pd.DataFrame({"wine_id": range(1, n + 1), "title": [f"W{i}" for i in range(n)], "winery": "x", "region": ["R"] * 3 + ["S"] * 3, "country": "France",
                      "color": "Red", "style_group": "Still", "variety": "Syrah", "grapes": ["Syrah"] * 3 + ["Merlot"] * 3, "critic_score": 90.0,
                      "n_critic_reviews": 1, "user_score": 4.0, "n_user_ratings": 10, "profile_source": "own",
                      "dedupe_key": [f"x|{i}" for i in range(n)], "n_aromas": 5, "flavors": [[]] * n})
    m = pd.concat([m, meta(**({"hist_price_usd": [np.nan] * n} | cols))], axis=1)
    groups = pd.DataFrame({"level": ["global"], "key": [""], "n_wines": [n]})
    return fpm.FlavorProfiles(meta=m, vectors=v, feature_names=[f"aroma:{c}" for c in "abcde"], groups=groups, group_vectors=v[:1])


RELIABLE = ["reliable"] * 6


def ranking(fp, **kw):
    r = fp.similar(1, k=5, local_share=0, **kw)
    return list(zip(r.wine_id, r.similarity))


def test_prices_do_not_affect_similarity_or_ranking():
    base = ranking(profiles())
    for prices in ([10.0] * 6, [10, 2013, 3300, 5, 1e6, 0.01]):
        assert ranking(profiles(hist_price_usd=list(map(float, prices)), hist_status=RELIABLE)) == base
    assert ranking(profiles(hist_price_usd=[20.0] * 6, hist_status=["conflicting"] * 6)) == base


def test_no_price_feature_in_the_vectors():
    src = Path(fpm.__file__).read_text(encoding="utf-8")
    body = src[src.index("def build_profiles("):src.index("    info = {")]
    assert "price" not in body.lower()


def test_unreliable_price_cannot_pass_a_price_filter():
    fp = profiles(hist_price_usd=[20.0] * 6, hist_status=["reliable", "conflicting", "suspect", "reliable", "reliable", None])
    assert {w for w, _ in ranking(fp, max_price=50)} == {4, 5}
    assert {w for w, _ in ranking(fp, min_price=1)} == {4, 5}
    assert len(ranking(fp)) == 5


def test_profiles_from_before_the_price_update_are_refused(tmp_path):
    fp = profiles()
    fp.info = {"format_version": fpm.FORMAT_VERSION - 1}
    fp.save(tmp_path)
    with pytest.raises(ValueError, match="rebuild"):
        fpm.FlavorProfiles.load(tmp_path)


def test_price_columns_survive_save_and_load(tmp_path):
    kw = dict(hist_price_usd=[20.0] * 6, hist_low_usd=[20.0] * 6, hist_high_usd=[20.0] * 6, hist_n=[1.0] * 6, hist_status=RELIABLE)
    fp = profiles(**kw)
    fp.info = {"format_version": fpm.FORMAT_VERSION}
    fp.save(tmp_path)
    back = fpm.FlavorProfiles.load(tmp_path)
    assert rules.price_info(back.meta.iloc[0]) == rules.price_info(fp.meta.iloc[0])
    assert rules.price_info(back.meta.iloc[0])["text"] == "Past price about $20 (vintage unknown; 750 ml assumed; not current)"


# ---------------------------------------------------------------- the app's answers
class _Rec:
    """WineRecommender's recommend() on the six-wine catalog, without loading files."""
    def __new__(cls, **cols):
        from wine_recommender.catalog.identify import WineIdentifier
        from wine_recommender.recommend.recommender import WineRecommender
        r = WineRecommender.__new__(WineRecommender)
        r.fp = profiles(**cols)
        r.identifier = WineIdentifier(r.fp)
        return r


HIST = dict(hist_price_usd=[20.0] * 6, hist_low_usd=[20.0] * 6, hist_high_usd=[20.0] * 6, hist_n=[1.0] * 6, hist_status=RELIABLE)


def retail_now(n):
    today = dt.date.today().isoformat()
    pick = lambda v: [v if i < n else None for i in range(6)]
    return dict(retail_price=[24.0 if i < n else np.nan for i in range(6)], retail_currency=pick("USD"), retail_name=pick("Shop"),
                retail_observed_at=pick(today), retail_bottle_ml=[750.0 if i < n else np.nan for i in range(6)], retail_url=pick("https://s/x"))


def test_recommendations_carry_labelled_prices_and_no_bare_amount():
    out = _Rec(**HIST).recommend(wine_id=1)
    for p in [out["reference"], *out["recommendations"]]:
        assert "price_usd" not in p
        assert p["price"]["text"].startswith("Past price") and not p["price"]["is_current"]


def test_price_filter_discloses_its_basis():
    assert "price_note" not in _Rec(**HIST).recommend(wine_id=1)
    f = _Rec(**HIST).recommend(wine_id=1, max_price=50)
    assert (f["price_filter"]["basis"], f["price_filter"]["max_usd"], f["price_filter"]["min_usd"]) == ("historical_estimate", 50, None)
    assert "not a current budget limit" in f["price_note"]
    assert _Rec(**HIST, **retail_now(6)).recommend(wine_id=1, max_price=50)["price_filter"]["basis"] == "current"
    mixed = _Rec(**HIST, **retail_now(3)).recommend(wine_id=1, max_price=50)["price_note"]
    assert "historical price estimates for 3 of these 5 wines, and current prices for 2" in mixed
    assert "historical price estimates" in _Rec(**HIST).recommend(wine_id=1, max_price=1)["note"]


def test_agent_sees_only_labelled_prices():
    from wine_recommender.agent import agent
    seen = agent._to_json(agent.Agent(_Rec(**HIST)).call_tool("find_similar_wines", {"wine_id": 1, "max_price": 50}))
    assert "price_usd" not in seen.replace("hist_price_usd", "") and "not current" in seen
    for phrase in ("is_current", "historical", "price_note", "availability"):
        assert phrase in agent.AGENT_SYSTEM


def test_gradio_demo_text_and_notice():
    pytest.importorskip("gradio")
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from demo import gradio_app as g
    rec = _Rec(**HIST)
    text = g.format_picks(rec.recommend(wine_id=1, max_price=50), "Picks:")
    assert text.count("not current)") == 5 and "Limit: under $50. Price limit applied to historical price estimates" in text
    assert not re.search(r"(?<!about )(?<!under )\$\d", text)
    config = str(g.build_app(rec, live=False).get_config_file())
    assert "not what a wine costs today" in config


def test_cheaper_followup_ignores_unreliable_prices():
    pytest.importorskip("gradio")
    sys.path.insert(0, str(Path(__file__).parents[2]))
    from demo.gradio_app import comparable_price
    assert comparable_price(info(20)) == 20
    assert comparable_price(info(20, 90)) is None
    assert comparable_price(info(20, {**RETAIL, "price": 35.0})) == 35


def test_store_command_migrates_and_backs_up(old_db, tmp_path):
    old_db.close()
    cmd = [sys.executable, "-m", "wine_recommender.pricing.store", "migrate", "--db", str(tmp_path / "old.db")]
    before = (tmp_path / "old.db").read_bytes()
    assert "Would add" in subprocess.run([*cmd, "--dry-run"], capture_output=True, text=True, check=True).stdout
    assert (tmp_path / "old.db").read_bytes() == before
    assert "Backup" in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    assert len(list((tmp_path / "processed").glob("*.db"))) == 1
    assert "Already" in subprocess.run([*cmd, "--dry-run"], capture_output=True, text=True, check=True).stdout


# ---------------------------------------------------------------- bottle size
@pytest.mark.parametrize("title,ml", [("Eiswein 375ml Riesling", 375), ("Aszu - 500 ml Tokaji", 500), ("Black Box 3 L Pinot", 3000),
    ("Cerequio - 1.5 L", 1500), ("BIB 3 liter Red", 3000), ("Ramandolo 750ml", 750), ("Opus One 2015", None), ("Cuvee 1843", None),
    ("Magnum Vinhos Red", None), ("Demi Sec", None), ("Split Oak", None), ("7.9 Malbec", None), ("L'Arco", None), (None, None)])
def test_size_stated_in_title(title, ml):
    assert rules.stated_ml(title) == ml


def test_assumed_and_recorded_sizes_stay_distinct():
    assumed, known = summary(rows(20)), summary(rows(20, bottle_ml=750))
    assert (assumed.hist_size_basis, known.hist_size_basis) == ("assumed", "recorded")
    assert pd.isna(assumed.hist_bottle_ml) and known.hist_bottle_ml == 750
    assert "750 ml assumed" in rules.price_info(assumed, TODAY)["text"]
    text = rules.price_info(known, TODAY)["text"]
    assert "750 ml" in text and "assumed" not in text
    assert rules.price_info(assumed, TODAY)["historical"]["bottle_ml"] is None


def test_partly_recorded_size_is_not_claimed_as_known():
    s = summary(rows(20, dict(price=21.0, bottle_ml=750)))
    assert s.hist_size_basis == "mixed" and pd.isna(s.hist_bottle_ml)
    assert "partly assumed" in rules.price_info(s, TODAY)["text"]


def test_half_bottle_title_is_never_treated_as_750():
    df = rows(30, title="Eiswein 375ml")
    assert flagged(df, "size_stated_in_title") == {1}
    s = summary(df)
    assert (s.hist_status, s.hist_size_basis, s.hist_bottle_ml) == ("other_size", "title", 375)
    assert "375 ml per its title" in rules.price_info(s, TODAY)["text"]
    assert df.bottle_ml.isna().all()  # the record itself is not filled in


def test_recorded_size_beats_the_title():
    s = summary(rows(30, title="Eiswein 375ml", bottle_ml=750))
    assert (s.hist_status, s.hist_size_basis) == ("reliable", "recorded")


def test_dessert_wine_without_a_size_is_not_assumed_750():
    s = summary(rows(30, style="Dessert"))
    assert (s.hist_status, s.hist_size_basis) == ("size_unknown", "unknown")
    assert "bottle size unknown" in rules.price_info(s, TODAY)["text"]
    assert summary(rows(30, style="Dessert", bottle_ml=750)).hist_status == "reliable"


@pytest.mark.parametrize("kw", [dict(title="Eiswein 375ml"), dict(style="Dessert"), dict(bottle_ml=1500)])
def test_doubtful_sizes_never_pass_a_price_filter(kw):
    df = rows(30, **kw)
    s = rules.summarize(df, rules.validate(df, TODAY))
    assert np.isnan(rules.filter_prices(s, TODAY)).all()


def test_unknown_size_never_conflicts_with_a_known_magnum():
    assert not flagged(rows(40, dict(price=40.0, bottle_ml=1500)), "price_conflict")
    assert flagged(rows(20, dict(price=40.0, bottle_ml=750)), "price_conflict") == {1, 2}


def test_sizes_are_never_mixed_in_one_estimate():
    s = summary(rows(20, dict(price=45.0, bottle_ml=1500), dict(price=12.0, bottle_ml=375)))
    assert (s.hist_price_usd, s.hist_low_usd, s.hist_high_usd, s.hist_n) == (20, 20, 20, 1)
    s = summary(rows(dict(price=45.0, bottle_ml=1500), dict(price=12.0, bottle_ml=375), dict(price=46.0, bottle_ml=1500)))
    assert (s.hist_price_usd, s.hist_bottle_ml, s.hist_status) == (45.5, 1500, "other_size")


# ---------------------------------------------------------------- current before historical
def test_current_price_takes_precedence_everywhere():
    df = rows(20, {**RETAIL, "price": 35.0})
    s = rules.summarize(df, rules.validate(df, TODAY))
    i = rules.price_info(s.loc[1], TODAY)
    assert i["text"].startswith("Current price $35") and i["historical"]["typical_usd"] == 20
    assert rules.filter_prices(s, TODAY)[0] == 35


@pytest.mark.parametrize("change", [dict(retailer=None), dict(observed_at="2026-01-01"), dict(observed_at="2027-01-01"), dict(price=-1.0),
    dict(source_url=None), dict(bottle_ml=1500), dict(bottle_ml=None), dict(currency="EUR")])
def test_unverified_current_price_falls_back_to_history(change):
    df = rows(20, {**RETAIL, "price": 35.0, **change})
    s = rules.summarize(df, rules.validate(df, TODAY))
    assert not rules.price_info(s.loc[1], TODAY)["is_current"]
    assert rules.filter_prices(s, TODAY)[0] == 20


def test_current_price_works_where_history_cannot():
    for hist in ((20, 90), ()):
        df = rows(*hist, {**RETAIL, "price": 35.0})
        s = rules.summarize(df, rules.validate(df, TODAY))
        assert rules.price_info(s.loc[1], TODAY)["is_current"] and rules.filter_prices(s, TODAY)[0] == 35


def test_invalid_newer_retail_price_does_not_hide_a_valid_one():
    i = info({**RETAIL, "price": 30.0, "observed_at": "2026-11-10"}, {**RETAIL, "price": 0.0, "observed_at": "2026-11-20"})
    assert i["current"]["amount"] == 30


def test_current_price_states_its_own_vintage():
    assert info({**RETAIL, "price": 30.0, "vintage": np.nan})["text"].endswith("(750 ml, vintage not recorded)")


# ---------------------------------------------------------------- recovery of overwritten prices
from wine_recommender.ingestion.adapters import wine_enthusiast  # noqa: E402
from wine_recommender.jobs import recover_prices  # noqa: E402

RAW = """country,description,points,price,title,variety,winery
France,First.,90,20,Maison 2015 Cuvee Red (Rhone),Syrah,Maison
France,Second.,91,24,Maison 2015 Cuvee Red (Rhone),Syrah,Maison
France,Third.,88,15,Maison NV Brut (Champagne),Champagne Blend,Maison
France,Fourth.,89,18,Maison NV Brut (Champagne),Champagne Blend,Maison
France,Fifth.,92,40,Other 2014 Grand (Rhone),Syrah,Other
"""


@pytest.fixture
def lossy(tmp_path):
    """A database as the old importer left it: the last price of each slot only."""
    raw, path = tmp_path / "wines.csv", tmp_path / "r.db"
    raw.write_text(RAW, encoding="utf-8")
    with WineDB(path, SCHEMA) as w:
        w.ingest_many(wine_enthusiast.read_records(raw))
        w.conn.execute("DELETE FROM wine_prices WHERE price IN (20, 15)")
    c = sqlite3.connect(path)
    c.execute("PRAGMA foreign_keys = ON")
    yield c, raw, path
    c.close()


def others(c):
    return [line for line in c.iterdump() if "wine_prices" not in line]


def test_recovery_restores_only_overwritten_prices(lossy):
    c, raw, _ = lossy
    before, rest = c.execute("SELECT * FROM wine_prices").fetchall(), others(c)
    missing, stats = recover_prices.plan(c, raw)
    assert sorted(m["price"] for m in missing) == [15, 20] and stats["already recorded"] == 3
    assert recover_prices.recover(c, missing) == 2
    after = c.execute("SELECT * FROM wine_prices").fetchall()
    assert set(before) <= set(after) and len(after) == 5
    assert others(c) == rest


def test_recovered_prices_are_undated_history_on_the_right_wine_and_vintage(lossy):
    c, raw, _ = lossy
    recover_prices.recover(c, recover_prices.plan(c, raw)[0])
    got = c.execute("SELECT p.price, w.name, v.vintage, p.price_type, p.source_name, p.observed_at, p.retailer, p.bottle_ml FROM wine_prices p "
                    "JOIN wines w USING(wine_id) LEFT JOIN wine_vintages v USING(vintage_id) WHERE p.price IN (15, 20) ORDER BY 1").fetchall()
    assert got == [(15.0, "Brut", None, "review", WE, None, None, None), (20.0, "Cuvee Red", 2015, "review", WE, None, None, None)]


def test_recovery_is_idempotent(lossy):
    c, raw, _ = lossy
    recover_prices.recover(c, recover_prices.plan(c, raw)[0])
    dump = list(c.iterdump())
    missing, _ = recover_prices.plan(c, raw)
    assert missing == [] and recover_prices.recover(c, missing) == 0
    assert list(c.iterdump()) == dump


def test_recovery_then_reimport_adds_nothing(lossy):
    c, raw, path = lossy
    recover_prices.recover(c, recover_prices.plan(c, raw)[0])
    with WineDB(path) as w:
        w.ingest_many(wine_enthusiast.read_records(raw))
    assert c.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0] == 5


def test_recovery_skips_what_it_cannot_place(lossy):
    c, raw, _ = lossy
    c.execute("DELETE FROM wine_sources WHERE tasting_note = 'First.'")
    c.execute("UPDATE wine_sources SET vintage_id = NULL WHERE tasting_note = 'Fifth.'")
    c.execute("DELETE FROM wine_prices WHERE price IN (18, 40)")
    c.commit()
    missing, stats = recover_prices.plan(c, raw)
    assert missing == []
    assert stats["skipped: review not in database"] == 1
    assert stats["skipped: vintage does not match the stored review"] == 1
    assert stats["skipped: slot holds no price, so nothing was overwritten"] == 2


def test_recovery_cannot_write_to_any_other_table(lossy, monkeypatch):
    c, raw, _ = lossy
    missing, _ = recover_prices.plan(c, raw)
    real = store.add_price
    for sql in ("UPDATE wines SET name = 'x'", "DELETE FROM wine_prices", "UPDATE wine_prices SET price = 1", "INSERT INTO grapes (name) VALUES ('x')"):
        def bad(conn, *a, sql=sql):
            conn.execute(sql)
            return real(conn, *a)
        monkeypatch.setattr(store, "add_price", bad)
        dump = list(c.iterdump())
        with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
            recover_prices.recover(c, missing)
        assert list(c.iterdump()) == dump


def test_recovery_rolls_back_on_an_unexpected_count(lossy):
    c, raw, _ = lossy
    missing, _ = recover_prices.plan(c, raw)
    dump = list(c.iterdump())
    with pytest.raises(RuntimeError, match="rolled back"):
        recover_prices.recover(c, missing + missing[:1])
    assert list(c.iterdump()) == dump


def test_recovery_command_backs_up_first(lossy, tmp_path):
    c, raw, path = lossy
    c.close()
    before = path.read_bytes()
    args = ["--db", str(path), "--csv", str(raw), "--report", str(tmp_path / "r.csv")]
    assert recover_prices.main([*args, "--dry-run"]) == 0
    assert path.read_bytes() == before
    assert recover_prices.main(args) == 0
    b = sqlite3.connect(next((tmp_path / "processed").glob("wines_before_price_recovery_*.db")))
    assert b.execute("SELECT COUNT(*) FROM wine_prices").fetchone()[0] == 3
    b.close()
    done = path.read_bytes()
    assert recover_prices.main(args) == 0
    assert path.read_bytes() == done and len(list((tmp_path / "processed").glob("*.db"))) == 1
