"""Explanations say only what is recorded; the frontend data has one complete, honest shape."""

import json
import re
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from test_scoring import CHERRY, OTHER, build, filler, wine
from wine_recommender.agent.agent import Agent
from wine_recommender.api.service import WineService
from wine_recommender.database import connection
from wine_recommender.pricing.rules import PRICE_COLS
from wine_recommender.ratings import store
from wine_recommender.recommend import cards
from wine_recommender.recommend import explain as ex
from wine_recommender.recommend.explain import Facts, explain, flavor_terms, limitations
from wine_recommender.recommend.recommender import WineRecommender

SCHEMA = store.__file__.replace("ratings", "database").replace("store.py", "schema.sql")
FAM = {"redcurrant": "Red fruit", "red berries": "Red fruit", "red fruit": "Red fruit", "lemon": "Citrus", "lime": "Citrus", "spice": "Spice",
       "pepper": "Spice", "herbs": "Herbal", "coconut": "Tropical fruit", "melon": "Tropical fruit", "coffee": "Toast & smoke", "toast": "Toast & smoke"}


def f(**kw):
    return Facts(**{"grapes": ["Grenache", "Syrah"], "region": "Provence", "country": "France", "color": "Rosé", "evidence": ex.NOTES, **kw})


def say(q=None, c=None, match="same", flavors=()):
    return explain(f(**(q or {})), f(**(c or {})), match, list(flavors), FAM)


# ---------------------------------------------------------------- flavor wording
@pytest.mark.parametrize("shared, terms", [
    (["redcurrant", "red berries", "red fruit", "lemon"], ["red fruit", "lemon"]),
    (["redcurrant", "lemon", "lime"], ["redcurrant", "citrus"]),
    (["spice", "herbs"], []), (["spice", "pepper"], ["pepper"]),
    (["coconut", "melon"], ["coconut", "melon"]), (["coffee", "toast"], ["coffee"]),
    (["unlisted"], ["unlisted"]), ([], [])])
def test_flavor_terms_do_not_repeat_or_pad(shared, terms):
    assert flavor_terms(shared, FAM) == terms


@pytest.mark.parametrize("q, c, claimed", [
    (ex.NOTES, ex.NOTES, True), (ex.COMMUNITY, ex.NOTES, True), (ex.NOTES, ex.SPARSE, False), (ex.SPARSE, ex.NOTES, False),
    (ex.NOTES, ex.INFERRED, False), (ex.INFERRED, ex.NOTES, False), (ex.UNKNOWN, ex.NOTES, False)])
def test_flavors_are_claimed_only_with_direct_evidence_on_both_sides(q, c, claimed):
    assert ("lemon" in say({"evidence": q}, {"evidence": c}, flavors=["lemon"])) is claimed


def test_written_notes_are_claimed_only_when_both_have_them():
    assert "Tasting notes for both" in say(flavors=["lemon"])
    assert "Tasting notes" not in say({"evidence": ex.COMMUNITY}, flavors=["lemon"])


@pytest.mark.parametrize("ev, text", [(ex.INFERRED, "Individual tasting notes are unavailable."), (ex.SPARSE, "Its tasting information is limited.")])
def test_data_limits_are_stated(ev, text):
    assert say(c={"evidence": ev}).endswith(text)


# ---------------------------------------------------------------- what the sentence claims
@pytest.mark.parametrize("q, c, match, text", [
    ({}, {}, "same", "Another Provence rosé listing the same grapes: Grenache and Syrah."),
    ({}, {"grapes": ["Grenache", "Cinsault", "Syrah"]}, "same", "Another Provence rosé with overlapping Grenache and Syrah grapes."),
    ({}, {"grapes": ["Grenache"]}, "same", "Another Provence rosé sharing the Grenache grape."),
    ({}, {"grapes": ["Merlot"]}, "same", "Another Provence rosé, though made from different grapes (Merlot)."),
    ({}, {"region": "Cotes de Provence"}, "related", "A Cotes de Provence rosé from a related region, listing the same grapes: Grenache and Syrah."),
    ({}, {"region": "Alsace", "grapes": ["Merlot"]}, "country", "A French rosé from Alsace, though made from different grapes (Merlot)."),
    ({}, {"region": "Napa", "country": "United States"}, "none", "A Napa rosé from United States, listing the same grapes: Grenache and Syrah."),
    ({"grapes": ["Merlot"], "color": "Red"}, {"grapes": ["Merlot"], "color": "Red"}, "same", "Another Provence Merlot."),
    ({"grapes": ["Merlot"], "color": "Red"}, {"grapes": ["Merlot"], "color": "Red", "region": "Napa", "country": "United States"}, "none",
     "A Napa Merlot from United States, the same grape variety."),
    ({}, {"style": "Sparkling"}, "same", "Another Provence sparkling rosé listing the same grapes: Grenache and Syrah, though sparkling rather than still."),
    ({}, {"color": "White", "grapes": []}, "same", "Another Provence white, though white rather than rosé. Its grape varieties are not recorded."),
    ({"winery": "X"}, {"winery": "X"}, "same", "Another Provence rosé from the same producer, listing the same grapes: Grenache and Syrah."),
    ({}, {"region": None, "country": None, "grapes": []}, "unknown", "A rosé. Its grape varieties are not recorded.")])
def test_sentence(q, c, match, text):
    assert say(q, c, match) == text


def test_explanation_is_deterministic_and_short():
    args = dict(q={"winery": "X"}, c={"winery": "X", "grapes": [f"G{i}" for i in range(9)] + ["Grenache", "Syrah"], "style": "Sparkling"}, match="related",
                flavors=["redcurrant", "lemon", "coffee", "pepper"])
    assert say(**args) == say(**args)
    assert say(**args).count(". ") <= 1 and len(say(**args)) < 260


def test_limitations_cover_flavor_grapes_region_and_price():
    codes = lambda q, c, p: [x["code"] for x in limitations(f(**q), f(**c), p)]
    assert codes({}, {}, "current") == []
    assert codes({}, {"evidence": ex.INFERRED, "grapes": [], "region": None}, "unavailable") == ["no_tasting_notes", "grapes_unknown", "region_unknown", "price_unavailable"]
    assert codes({"evidence": ex.SPARSE}, {"evidence": ex.COMMUNITY}, "conflicting") == ["community_flavor_profile", "reference_flavor_limited", "price_conflicting"]


# ---------------------------------------------------------------- pricing, as labelled by price_info
def price(**kw):
    m = pd.Series({**dict.fromkeys(PRICE_COLS), **kw})
    p = cards.pricing(m)
    assert p["text"] == cards.price_info(m)["text"]
    return p


def test_historical_price_is_never_current_and_an_assumed_bottle_is_not_verified():
    p = price(hist_price_usd=20.0, hist_low_usd=18.0, hist_high_usd=22.0, hist_n=2, hist_status="reliable", hist_size_basis="assumed")
    assert (p["status"], p["is_current"], p["amount"], p["low"], p["high"], p["currency"]) == ("historical", False, 20.0, 18.0, 22.0, "USD")
    assert (p["bottle_ml"], p["bottle_size_status"], p["observed_at"], p["retailer"]) == (750, "assumed", None, None)


@pytest.mark.parametrize("basis, ml, want", [("recorded", 1500, ("verified", 1500)), ("title", 375, ("from_title", 375)), ("unknown", None, ("unknown", None))])
def test_bottle_size_status(basis, ml, want):
    p = price(hist_price_usd=20.0, hist_low_usd=20.0, hist_high_usd=20.0, hist_n=1, hist_status="reliable", hist_size_basis=basis, hist_bottle_ml=ml)
    assert (p["bottle_size_status"], p["bottle_ml"]) == want


def test_conflicting_unreliable_and_missing_prices_have_no_amount():
    p = price(hist_price_usd=50.0, hist_low_usd=10.0, hist_high_usd=90.0, hist_n=2, hist_status="conflicting", hist_size_basis="assumed")
    assert (p["status"], p["amount"], p["low"], p["high"]) == ("conflicting", None, 10.0, 90.0)
    for p, status in ((price(hist_status="suspect"), "unreliable"), (price(), "unavailable")):
        assert p["status"] == status and p["bottle_size_status"] == "unknown"
        assert all(p[k] is None for k in ("amount", "low", "high", "currency", "bottle_ml"))


def test_current_price_carries_shop_and_date():
    import datetime as dt
    p = price(retail_price=25.0, retail_currency="USD", retail_name="Shop", retail_observed_at=dt.date.today().isoformat(), retail_bottle_ml=750, retail_url="http://s")
    assert (p["status"], p["is_current"], p["amount"], p["retailer"], p["bottle_size_status"]) == ("current", True, 25.0, "Shop", "verified")


# ---------------------------------------------------------------- whole responses
@pytest.fixture
def rec(tmp_path, monkeypatch):
    ws = [wine(1, price=20.0), wine(2, price=15.0), wine(3), wine(4, aromas=CHERRY[:2]), wine(5, aromas=(), n=50),
          wine(6, aromas=("plum",), n=50), wine(7, "Merlot"), *filler()]
    for w in ws:
        if w["hist_price_usd"]:
            w.update(hist_low_usd=w["hist_price_usd"], hist_high_usd=w["hist_price_usd"], hist_n=1, hist_size_basis="assumed")
    fp = build(*ws)
    c = sqlite3.connect(tmp_path / "w.db")
    c.executescript(open(SCHEMA, encoding="utf-8").read())
    for w in ws:
        c.execute("INSERT INTO wines (wine_id, name, abv) VALUES (?, ?, 13)", (w["wine_id"], w["name"]))
        for a in w["aromas"]:
            c.execute("INSERT INTO wine_aromas (wine_id, aroma_name, aroma_category) VALUES (?,?,?)", (w["wine_id"], a, {"cherry": "Red fruit", "plum": "Black fruit"}.get(a)))
        if w["aromas"] and w["wine_id"] != 3:  # wine 3: flavors, but no written note
            c.execute("INSERT INTO wine_sources (wine_id, source_name, external_id, tasting_note) VALUES (?, 'WE', ?, 'A note.')", (w["wine_id"], str(w["wine_id"])))
    c.execute("INSERT INTO wine_vintages (wine_id, vintage) VALUES (1, 2015), (1, 2017), (2, 2016), (2, NULL)")
    c.execute("INSERT INTO wine_sensory (wine_id, body, acidity) VALUES (1, 4, 2)")
    c.execute("INSERT INTO wine_ratings (wine_id, score, scale, source) VALUES (1, 90, 100, 'WE'), (1, 92, 100, 'WE')")
    c.execute("INSERT INTO wine_ratings (wine_id, score, scale, rating_count, source) VALUES (1, 4.1, 5, 30, 'X users')")
    c.commit()
    c.close()
    monkeypatch.setattr(connection, "DATABASE_PATH", tmp_path / "w.db")
    r = WineRecommender.__new__(WineRecommender)
    r.fp, r._families = fp, None
    r.identifier = SimpleNamespace(summary=lambda row: {"wine": fp.meta["title"].iat[row]},
                                   from_text=None)
    return r


def pick(result, wine_id):
    return next(p for p in result["recommendations"] if p["identity"]["wine_id"] == wine_id)


def shape(x):
    return {k: shape(v) for k, v in x.items()} if isinstance(x, dict) else None


def test_every_pick_has_the_same_keys_and_is_strict_json(rec):
    r = WineService(rec).recommend(1, k=10)
    blocks = [{k: shape(p[k]) for k in ("identity", "characteristics", "ratings", "pricing")} for p in [r["reference"], *r["recommendations"]]]
    assert len(blocks) > 5 and all(b == blocks[0] for b in blocks)
    json.dumps(r, allow_nan=False)
    assert shape(WineService(rec).wine(5)) == blocks[0]


def test_flavor_evidence_levels(rec):
    r = rec.recommend(wine_id=1, k=10)
    level = {i: pick(r, i)["characteristics"]["flavor_source"] for i in (2, 3, 4, 5, 6)}
    assert level == {2: ex.NOTES, 3: ex.COMMUNITY, 4: ex.SPARSE, 5: ex.INFERRED, 6: ex.SPARSE}
    assert {i for i in level if pick(r, i)["characteristics"]["flavor_is_inferred"]} == {5, 6}


def test_inferred_flavors_are_kept_apart_and_never_explained(rec):
    r = rec.recommend(wine_id=1, k=10)
    p = pick(r, 5)
    ch = p["characteristics"]
    assert ch["documented_flavors"] == [] and ch["inferred_flavors"] and ch["tasting_note_count"] == 0 and not ch["has_tasting_notes"]
    assert p["recommendation"]["shared_flavors"] == [] == p["shared_flavors"]
    assert not any(a in p["explanation"] for a in (*CHERRY, *OTHER)) and "unavailable" in p["explanation"]
    assert pick(r, 6)["characteristics"]["documented_flavors"] == ["plum"]


def test_flavors_from_an_inferred_reference_are_never_shared(rec):
    for p in rec.recommend(wine_id=5, k=10)["recommendations"]:
        assert p["recommendation"]["shared_flavors"] == [] and "reference_flavor_limited" in [x["code"] for x in p["recommendation"]["limitations"]]


def test_shared_flavors_are_documented_for_both_wines(rec):
    p = pick(rec.recommend(wine_id=1, k=10), 2)
    assert p["recommendation"]["shared_flavors"] and set(p["recommendation"]["shared_flavors"]) <= set(CHERRY)


def test_components_reproduce_the_score(rec):
    r = rec.recommend(wine_id=1, k=10)
    for p in r["recommendations"]:
        parts = p["recommendation"]["components"].values()
        assert sum(x["weight"] for x in parts) == pytest.approx(1, abs=1e-3)
        assert sum(x["score"] * x["weight"] for x in parts) == pytest.approx(p["recommendation"]["similarity_score"], abs=0.6)
        assert p["recommendation"]["similarity_score"] == p["similarity_pct"]


def test_component_the_reference_lacks_is_null(rec):
    r = rec.recommend(label={"color": "Red", "region": "Rhone", "country": "France"}, k=3)
    c = r["recommendations"][0]["recommendation"]["components"]
    assert c["grape"] == {"score": None, "weight": None} and c["flavor"]["weight"] + c["region"]["weight"] == pytest.approx(1, abs=1e-3)
    assert all(p["recommendation"]["shared_flavors"] == [] for p in r["recommendations"])


def test_order_and_scores_are_exactly_the_rankers(rec, monkeypatch):
    for name in ("balanced", "original"):
        monkeypatch.setenv("WINE_SCORING", name)
        want = rec.fp.similar(1, k=10)
        got = rec.recommend(wine_id=1, k=10)
        assert [p["identity"]["wine_id"] for p in got["recommendations"]] == want.wine_id.tolist()
        assert [p["similarity_pct"] for p in got["recommendations"]] == [round(100 * max(0, s)) for s in want.similarity]
        assert got["score_info"]["method"] == name
    assert got["recommendations"][0]["recommendation"]["components"] is None


def test_region_match_agrees_with_the_region_score(rec):
    for p in rec.recommend(wine_id=1, k=10)["recommendations"]:
        score = p["recommendation"]["components"]["region"]["score"]
        assert {"same": 100, "related": 80, "country": 25, "none": 0}[p["recommendation"]["shared_region"]["match"]] == score


def test_score_is_explained_honestly(rec):
    s = rec.recommend(wine_id=1)["score_info"]
    assert s["label"] == "Similarity score" and "not a probability" in s["description"] and "grape" in s["description"]
    assert not any("confidence" in k for k in re.findall(r'"(\w+)":', json.dumps(rec.recommend(wine_id=1), default=str)))


def test_identity_ratings_and_vintages(rec):
    a, b = rec.cards([1, 2])[1], rec.cards([2])[2]
    assert a["identity"]["vintage"] is None and a["identity"]["vintages"] == {"from": 2015, "to": 2017, "count": 2}
    assert a["characteristics"]["tasting_note_count"] == 1
    assert b["identity"]["vintage"] == 2016 and a["identity"]["appellation"] is None and a["identity"]["abv"] == 13
    assert a["characteristics"]["structure"]["body"]["value"] == 4 and a["characteristics"]["structure"]["tannin"]["value"] is None
    assert a["characteristics"]["structure"]["acidity"]["used_in_score"] is False
    assert a["ratings"]["sources"] == [{"source": "WE", "type": "critic", "score": 91.0, "scale": 100.0, "count": 2},
                                       {"source": "X users", "type": "user", "score": 4.1, "scale": 5.0, "count": 30}]
    assert a["ratings"]["critic_rating"] is None and a["ratings"]["critic_rating_scale"] is None and b["ratings"]["user_rating_count"] is None


@pytest.mark.parametrize("title, winery, want", [("Rosé 2015", "Chateau X", "Chateau X Rosé 2015"), ("Antinori Tignanello", "Antinori", "Antinori Tignanello"),
                                                 ("Cuvee", None, "Cuvee"), (None, "Yonne", "Yonne"), (None, None, None)])
def test_display_name(title, winery, want):
    assert cards.display_name(title, winery) == want


def test_database_is_only_read(rec):
    before = connection.DATABASE_PATH.read_bytes()
    WineService(rec).recommend(1, k=10)
    assert connection.DATABASE_PATH.read_bytes() == before


def test_works_without_the_database(rec, tmp_path, monkeypatch):
    monkeypatch.setattr(connection, "DATABASE_PATH", tmp_path / "missing.db")
    r = WineService(rec).recommend(1, k=10)
    p = r["recommendations"][0]
    assert p["identity"]["name"] is None and p["characteristics"]["tasting_note_count"] is None and p["ratings"]["sources"] == []
    assert p["recommendation"]["explanation"] and not (tmp_path / "missing.db").exists()
    assert pick(r, 5)["characteristics"]["documented_flavors"] == []


def test_no_matches(rec):
    r = WineService(rec).recommend(1, max_price=1)
    assert r["recommendations"] == [] and r["message"] and r["score_info"]["label"] and r["reference"]["identity"]["wine_id"] == 1


@pytest.mark.parametrize("args, code", [((999999,), "not_found"), (("x",), "bad_request"), ((1.5,), "bad_request"), ((True,), "bad_request"), ((float("nan"),), "bad_request"),
                                        ((1, 0), "bad_request"), ((1, 99), "bad_request"), ((1, 5, -1), "bad_request"), ((1, 5, float("inf")), "bad_request"),
                                        ((1, 5, None, None, "blue"), "bad_request")])
def test_bad_requests_return_an_error_object(rec, args, code):
    assert WineService(rec).recommend(*args)["error"]["code"] == code


def test_internal_errors_do_not_leak(rec, monkeypatch):
    monkeypatch.setattr(rec, "recommend", lambda **k: 1 / 0)
    assert WineService(rec).recommend(1) == {"error": {"code": "internal", "message": "Something went wrong."}}


def test_search_returns_cards(rec):
    rec.identifier.from_text = lambda t: SimpleNamespace(to_dict=lambda: {"matched": t == "yes", "wine_id": 1 if t == "yes" else None, "wine": None,
                                                                          "candidates": [{"wine_id": 2}, {"wine_id": 3}], "note": None if t == "yes" else "Which?"})
    api = WineService(rec)
    assert api.search("yes")["wine"]["identity"]["wine_id"] == 1 and api.search("yes")["candidates"] == []
    no = api.search("no")
    assert no["wine"] is None and [c["identity"]["wine_id"] for c in no["candidates"]] == [2, 3] and no["message"] == "Which?"
    assert api.search("  ")["error"]["code"] == api.search(None)["error"]["code"] == "bad_request"


# ---------------------------------------------------------------- the rest of the app
def test_previous_fields_are_still_there(rec):
    r = rec.recommend(wine_id=1, max_price=30)
    assert {"wine", "winery", "variety", "style", "region", "country", "price", "critic_score", "user_rating", "similarity_pct", "why", "shared_flavors"} <= set(r["recommendations"][0])
    assert r["reference"]["wine"] and r["price_filter"] and r["price_note"]


def test_agent_gets_the_short_form_in_the_same_order(rec):
    full = rec.recommend(wine_id=1, k=5)
    out = Agent(rec).call_tool("find_similar_wines", {"wine_id": 1, "k": 5})
    assert [p["wine"] for p in out["recommendations"]] == [p["wine"] for p in full["recommendations"]]
    assert all("identity" not in p and "why" not in p and p["explanation"] and p["price"]["text"] for p in out["recommendations"])
    assert "identity" not in out["reference"] and out["score_info"]
    assert "error" in Agent(rec).call_tool("find_similar_wines", {"wine_id": 999999})


def test_limited_notes_are_not_called_missing():
    fp = build(*[wine(i) for i in range(1, 6)], wine(8, aromas=(), n=50), wine(9, aromas=("plum",), n=50), *filler())
    fp._has_review = np.asarray(fp.meta.wine_id == 9)
    why = fp.similar(1, k=20, scoring="balanced").set_index("wine_id").match
    assert why[8].endswith("(no tasting notes)") and why[9].endswith("(limited tasting notes)")
