"""Grape synonyms, blend display, and the Whispering Angel / The Palm correction."""

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wine_recommender.catalog.identify import WineIdentifier
from wine_recommender.jobs import fix_whispering_angel as job
from wine_recommender.pricing.rules import PRICE_COLS
from wine_recommender.ratings import store
from wine_recommender.recommend.flavor_profiles import META_COLS, SENSORY_COLS, build_profiles
from wine_recommender.recommend.grapes import canonical_grape, grape_list, variety_text

SCHEMA = Path(store.__file__).parents[1] / "database" / "schema.sql"


@pytest.mark.parametrize("a, b", [
    ("Rolle", "Vermentino"), ("Garnacha", "Grenache"), ("shiraz", "Syrah"), ("Tinta Roriz", "Tempranillo"),
    ("Aragonez", "Tempranillo"), ("Aragonês", "Tempranillo"), ("Monastrell", "Mourvèdre"), ("mourvedre", "Mourvèdre"),
    ("Primitivo", "Zinfandel"), ("PINOT GRIGIO", "Pinot Gris")])
def test_synonyms_share_one_name(a, b):
    assert canonical_grape(a) == canonical_grape(b) == b


@pytest.mark.parametrize("name", ["Garnacha Blanca", "Grenache Blanc", "Garnacha Tintorera", "Vermentino Nero",
                                  "Petite Sirah", "Pinot Noir", "Pinot Blanc"])
def test_different_grapes_are_left_alone(name):
    assert canonical_grape(name) == name


def test_synonyms_count_once_and_blends_stay_whole():
    assert grape_list("Cinsault|Grenache|Rolle|Syrah|Vermentino") == ["Cinsault", "Grenache", "Vermentino", "Syrah"]
    assert grape_list("Cinsault|Merlot") == ["Cinsault", "Merlot"]
    assert grape_list(None) == grape_list(float("nan")) == grape_list("") == []


@pytest.mark.parametrize("variety, grapes, shown", [
    ("Grenache", "Cinsault|Grenache|Rolle|Syrah|Vermentino", "Grenache, Cinsault, Vermentino, Syrah"),
    ("Cinsault-Grenache-Syrah", "Cinsault|Grenache|Syrah", "Cinsault, Grenache, Syrah"),
    ("Shiraz", "Merlot|Syrah", "Syrah, Merlot"),
    ("Red Blend", "Merlot|Syrah", "Red Blend (Merlot, Syrah)"),
    ("Red Blend", None, "Red Blend"),
    ("Primitivo", "Primitivo", "Primitivo"),
    ("Primitivo-Zinfandel", "Primitivo|Zinfandel", "Zinfandel"),
    ("Tempranillo Blend", "Tempranillo", "Tempranillo Blend"),
    ("Chardonnay", None, "Chardonnay"),
    (None, None, None)])
def test_display_shows_every_documented_grape_and_invents_none(variety, grapes, shown):
    assert variety_text(variety, grapes) == shown


@pytest.fixture(scope="module")
def fp():
    grapes = ["Rolle", "Vermentino", "Rolle|Vermentino", "Merlot", "Syrah", "Syrah", "Syrah"]
    f = pd.DataFrame([{"wine_id": i, "title": f"W{i}", "name": f"W{i}", "winery": f"Y{i}", "region": f"R{i}", "country": "X",
                       "color": "Red", "style": None, "varietal": None, "grapes": g, "variety": g.split("|")[0],
                       "n_user_ratings": 0} for i, g in enumerate(grapes, 1)])
    for c in [*META_COLS, *SENSORY_COLS]:
        if c not in f:
            f[c] = 1.0 if c in SENSORY_COLS else np.nan
    a = pd.DataFrame([(i, c, n, 1.0) for i in f.wine_id for c, n in (("Fruit", "cherry"), ("Spice", "pepper"))],
                     columns=["wine_id", "category", "name", "intensity"])
    return build_profiles(f, a, with_reviews=False)


def test_similarity_treats_synonyms_as_one_grape(fp):
    assert fp._n_grapes.tolist() == [1] * 7 and fp._grapes.max() == 1
    assert "rolle" not in fp._grape_id
    assert fp._grape_ids("Rolle") == fp._grape_ids("Vermentino") == fp._grape_ids("Rolle, Vermentino") != []
    match = fp.similar(1, k=6).set_index("wine_id").match
    assert "Vermentino" in match[2] and "Vermentino" in match[3] and "grape" not in match[4].lower()


def test_label_under_a_synonym_finds_the_grapes_profile(fp):
    assert fp.profile_for("Red", "Shiraz")[1] == fp.profile_for("Red", "Syrah")[1] == "variety"
    assert fp.profile_for("Red", "Nothing")[1] != "variety"


def test_saved_metadata_keeps_source_names(fp):
    assert fp.meta.grapes.tolist()[:3] == ["Rolle", "Vermentino", "Rolle|Vermentino"]


def test_identification_shows_the_whole_blend():
    row = dict.fromkeys(["title", "winery", "color", "style_group", "region", "country", "critic_score", "user_score", *PRICE_COLS])
    meta = pd.DataFrame([{**row, "wine_id": 1, "variety": "Grenache", "grapes": "Grenache|Rolle|Vermentino", "flavors": []}])
    s = WineIdentifier.summary(SimpleNamespace(fp=SimpleNamespace(meta=meta)), 0)
    assert s["variety"] == "Grenache, Vermentino" and s["grapes"] == ["Grenache", "Vermentino"]


# ---------------------------------------------------------------- the correction
A, P = job.ANGEL, job.PALM


@pytest.fixture
def db(tmp_path):
    c = sqlite3.connect(tmp_path / "w.db")
    c.executescript(SCHEMA.read_text(encoding="utf-8"))
    c.executescript(f"""
        INSERT INTO wines (wine_id, name, varietal, color) VALUES
            ({A}, 'Whispering Angel', 'Grenache', 'Rosé'), ({P}, 'The Palm', NULL, 'Rosé'), (1, 'Other', 'Grenache', 'Red');
        INSERT INTO grapes (grape_id, name) VALUES (1, 'Grenache'), (2, 'Rolle'), (3, 'Vermentino');
        INSERT INTO wine_grapes VALUES ({A}, 1, 100), ({A}, 2, NULL), ({A}, 3, 100), ({P}, 1, NULL), (1, 1, 100);
        INSERT INTO foods VALUES (1, 'Pork', 'Meat');
        INSERT INTO wine_pairings VALUES ({A}, 1, 'X-Wines');
        INSERT INTO wine_vintages VALUES (10, {A}, 2019), (11, {A}, NULL), (12, 1, 2019);
        INSERT INTO wine_sources (wine_id, source_name, external_id) VALUES
            ({A}, 'X-Wines', '111397'), ({A}, 'X-Wines', '111921'), ({A}, 'Wine Enthusiast', '111921');
        INSERT INTO user_ratings (source, user_id, wine_id, vintage_id, score, scale, external_id) VALUES
            ('X-Wines','a',{A},10,5,5,'1'), ('X-Wines','b',{A},10,3,5,'2'), ('X-Wines','c',{A},11,2,5,'3'), ('X-Wines','d',1,12,1,5,'4');
        INSERT INTO wine_ratings (wine_id, score, scale, rating_count, source) VALUES
            ({A}, 3.333, 5, 3, 'X-Wines users'), (1, 1, 5, 1, 'X-Wines users'), ({A}, 88, 100, NULL, 'Wine Enthusiast');
    """)
    yield c
    c.close()


def test_fix_moves_the_record_its_ratings_and_vintages(db):
    assert job.fix(db, ["2", "3"], 2) == {A: (5.0, 1), P: (2.5, 2)}
    assert db.execute("SELECT wine_id, source_name, external_id FROM wine_sources ORDER BY source_id").fetchall() == [
        (A, "X-Wines", "111397"), (P, "X-Wines", "111921"), (A, "Wine Enthusiast", "111921")]
    assert db.execute("""SELECT u.external_id, u.wine_id, v.wine_id, v.vintage, u.score
                         FROM user_ratings u JOIN wine_vintages v USING (vintage_id) ORDER BY 1""").fetchall() == [
        ("1", A, A, 2019, 5), ("2", P, P, 2019, 3), ("3", P, P, None, 2), ("4", 1, 1, 2019, 1)]
    assert sorted(db.execute("SELECT wine_id, source, score FROM wine_ratings")) == sorted([
        (A, "X-Wines users", 5.0), (P, "X-Wines users", 2.5), (1, "X-Wines users", 1.0), (A, "Wine Enthusiast", 88.0)])
    assert db.execute("SELECT wine_id FROM wine_pairings ORDER BY 1").fetchall() == [(A,), (P,)]


def test_fix_keeps_every_grape_and_clears_only_the_palms_values(db):
    job.fix(db, ["2", "3"], 2)
    assert db.execute("SELECT wine_id, grape_id, blend_percentage FROM wine_grapes ORDER BY 1, 2").fetchall() == [
        (1, 1, 100), (A, 1, None), (A, 2, None), (A, 3, 100), (P, 1, None)]
    assert dict(db.execute("SELECT wine_id, varietal FROM wines").fetchall()) == {A: None, P: None, 1: "Grenache"}


TRIGGER = "CREATE TRIGGER t AFTER UPDATE OF wine_id ON user_ratings BEGIN {} END"


@pytest.mark.parametrize("ids, n, before", [
    (["2", "3"], 3, ""), (["2", "4"], 2, ""), (["2", "99"], 2, ""),
    (["2", "3"], 2, "UPDATE wines SET varietal = 'Rolle'"),
    (["2", "3"], 2, "UPDATE wine_sources SET vintage_id = 10"),
    (["2", "3"], 2, TRIGGER.format("UPDATE user_ratings SET score = 1 WHERE user_rating_id = new.user_rating_id;")),
    (["2", "3"], 2, TRIGGER.format("DELETE FROM wine_prices;"))])
def test_any_surprise_rolls_everything_back(db, ids, n, before):
    if before:
        db.execute(before)
    db.commit()
    dump = list(db.iterdump())
    with pytest.raises((RuntimeError, sqlite3.DatabaseError)):
        job.fix(db, ids, n)
    assert list(db.iterdump()) == dump


def test_command_previews_backs_up_and_is_safe_to_rerun(db, tmp_path, monkeypatch):
    db.commit()
    monkeypatch.setattr(job.fix, "__defaults__", (2,))
    (tmp_path / "r.csv").write_text("RatingID,UserID,WineID,Vintage,Rating,Date\n1,a,111397,2019,5,x\n"
                                    "2,b,111921,2019,3,x\n3,c,111921,N.V.,2,x\n", encoding="utf-8")
    prof = tmp_path / "p"
    prof.mkdir()
    meta = pd.DataFrame({"wine_id": [1, A, P], "variety": ["Grenache", "Grenache", "Grenache Blend"],
                         "grapes": ["Grenache", "Grenache|Rolle|Vermentino", "Grenache"],
                         "user_score": [1.0, 3.33, None], "n_user_ratings": [1, 3, 0]})
    meta.to_parquet(prof / "meta.parquet", index=False)
    args = ["--db", str(tmp_path / "w.db"), "--ratings", str(tmp_path / "r.csv"), "--profiles", str(prof)]
    raw = (tmp_path / "w.db").read_bytes()
    assert job.main(args) == 0
    assert (tmp_path / "w.db").read_bytes() == raw and pd.read_parquet(prof / "meta.parquet").equals(meta)
    assert job.main([*args, "--apply"]) == 0
    got = pd.read_parquet(prof / "meta.parquet")
    assert got.variety.tolist() == ["Grenache", "Grenache-Rolle-Vermentino", "Grenache Blend"]
    assert got.user_score.tolist() == [1.0, 5.0, 2.5] and got.n_user_ratings.tolist() == [1, 1, 2]
    assert got.dtypes.equals(meta.dtypes)
    dump = list(db.iterdump())
    assert job.main([*args, "--apply"]) == 0 and list(db.iterdump()) == dump
    for kind in ("*.db", "*.parquet"):
        assert len(list((tmp_path / "processed").glob(kind))) == 1
