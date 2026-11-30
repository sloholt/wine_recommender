"""Ranking: one score of flavor, grapes and region; eligibility, duplicates, full lists, fallback."""

import numpy as np
import pandas as pd
import pytest

from wine_recommender.recommend import scoring
from wine_recommender.recommend.flavor_profiles import META_COLS, SENSORY_COLS, build_profiles
from wine_recommender.recommend.recommender import WineRecommender
from wine_recommender.recommend.scoring import CONFIGS, Scoring, name_identity

CHERRY = ("cherry", "plum", "smoke", "leather")


def wine(i, grapes="Syrah", region="Rhone", country="France", aromas=CHERRY, name=None, winery=None, color="Red", style=None, n=0, price=None, **kw):
    return {"wine_id": i, "title": f"W{i}", "name": name or f"Cuvee{'abcdefghijklmnopqrstuvwxyz'[i % 26]}{i}", "winery": winery or f"House{i}",
            "region": region, "country": country, "color": color, "style": style, "varietal": None, "grapes": grapes,
            "variety": kw.pop("variety", None) or (grapes or "Red Blend").split("|")[0], "n_user_ratings": n, "hist_price_usd": price,
            "hist_status": "reliable" if price else None, "aromas": aromas, **kw}


def build(*wines):
    f = pd.DataFrame(wines)
    for c in [*META_COLS, *SENSORY_COLS]:
        if c not in f and c != "style_group":
            f[c] = 2.0 if c in SENSORY_COLS else np.nan
    f["hist_price_usd"] = f["hist_price_usd"].astype(float)
    a = pd.DataFrame([(w["wine_id"], "Any", x, 1.0) for w in wines for x in w["aromas"]], columns=["wine_id", "category", "name", "intensity"])
    return build_profiles(f.drop(columns="aromas"), a, with_reviews=False)


def use(monkeypatch, **kw):
    monkeypatch.setitem(CONFIGS, "t", Scoring(**{"flavor": 0.55, "grape": 0.25, "region": 0.2, **kw}))
    return {"scoring": "t"}


def ids(r):
    return r.wine_id.tolist()


OTHER = ("mint", "rose", "honey", "lime")


def filler(start=50, n=6):
    """Unrelated wines, so groups exist and no aroma is on every wine."""
    return [wine(i, "Merlot", "Napa", "USA", OTHER) for i in range(start, start + n)]


def test_grape_and_region_lift_a_wine_over_an_equal_taste():
    fp = build(wine(1), wine(2, "Malbec", "Cahors"), wine(3), wine(4, region="Languedoc"), wine(5, "Merlot"), *filler())
    r = fp.similar(1, k=4, scoring="balanced")
    assert ids(r)[0] == 3 and ids(r)[-1] in (2, 50, 51, 52, 53, 54, 55)
    assert ids(r).index(4) < ids(r).index(2) and ids(r).index(5) < ids(r).index(2)


def test_same_main_grape_counts_even_if_one_listing_omits_the_rest(monkeypatch):
    fp = build(wine(1, "Cabernet|Malbec|Merlot|Verdot", variety="Cabernet"), wine(2, "Cabernet"), wine(3, "Merlot"), wine(4, "Cabernet|Malbec|Merlot|Verdot"), *filler())
    s = fp.similar(1, k=3, scoring="balanced").set_index("wine_id").similarity
    assert s[4] > s[2] > s[3]
    s = fp.similar(1, k=3, **use(monkeypatch, main_grape=0)).set_index("wine_id").similarity
    assert s[2] == s[3]


def test_related_region_beats_same_country_beats_elsewhere(monkeypatch):
    kw = use(monkeypatch)
    fp = build(wine(1, region="Provence"), wine(2, region="Provence"), wine(3, region="Cotes de Provence"), wine(4, region="Alsace"),
               wine(5, region="Barossa", country="Australia"), *filler())
    s = fp.similar(1, k=4, **kw).set_index("wine_id").similarity
    assert s[2] > s[3] > s[4] > s[5]


def test_region_of_the_same_name_in_another_country_is_not_local():
    fp = build(wine(1, region="La Rioja", country="Spain"), wine(2, region="La Rioja", country="Argentina"), wine(3, region="La Rioja", country="Spain"), *filler())
    assert ids(fp.similar(1, k=2, scoring="balanced")) == [3, 2]


def test_flavor_still_decides_between_equal_grapes_and_regions():
    fp = build(wine(1), wine(2, aromas=OTHER), wine(3), *filler())
    assert ids(fp.similar(1, k=2, scoring="balanced")) == [3, 2]


def test_no_fixed_quota_displaces_a_stronger_match():
    fp = build(wine(1), *[wine(i) for i in range(2, 8)], *filler())
    assert set(ids(fp.similar(1, k=6, scoring="balanced"))) == set(range(2, 8))


def test_acidity_has_no_influence_and_can_be_restored(monkeypatch):
    wines = [wine(1, acidity=1.0), wine(2, acidity=3.0), wine(3, acidity=1.0), *[wine(i, "Merlot", "Napa", "USA", OTHER, acidity=2.0) for i in range(50, 56)]]
    fp = build(*wines)
    s = fp.similar(1, k=2, scoring="balanced").set_index("wine_id").similarity
    assert s[2] == pytest.approx(s[3], abs=1e-3)
    s = fp.similar(1, k=2, **use(monkeypatch, acidity=1.0)).set_index("wine_id").similarity
    assert s[2] < s[3] - 0.01


def test_common_aromas_count_less_than_rare_ones(monkeypatch):
    many = [wine(i, "Merlot", "Napa", "USA", ("spice", f"x{i}")) for i in range(50, 70)]
    fp = build(wine(1, None, None, None, ("spice", "petrol")), wine(2, None, None, None, ("spice", "jam")), wine(3, None, None, None, ("petrol", "figs")), *many)

    def gap(**kw):
        s = fp.similar(1, k=22, **use(monkeypatch, **kw)).set_index("wine_id").similarity
        return s[3] - s[2]
    assert gap(common_aroma=0.1) > gap(common_aroma=1.0)


def test_sparse_notes_earn_less_trust(monkeypatch):
    fp = build(wine(1, aromas=CHERRY), wine(2, aromas=CHERRY), wine(3, aromas=CHERRY[:2]), *filler())
    on = fp.similar(1, k=2, **use(monkeypatch)).set_index("wine_id").similarity
    off = fp.similar(1, k=2, **use(monkeypatch, evidence=0)).set_index("wine_id").similarity
    assert on[2] - on[3] > off[2] - off[3] and on.max() < off.max() <= 1


def test_missing_information_never_raises_a_score():
    fp = build(wine(1), wine(2), wine(3, grapes=None), wine(4, region=None), wine(5, None, None), *filler())
    s = fp.similar(1, k=4, scoring="balanced").set_index("wine_id").similarity
    assert s[2] > s[3] > s[5] and s[2] > s[4] > s[5]


def test_scores_stay_between_0_and_1():
    fp = build(*[wine(i) for i in range(1, 5)], *filler())
    r = fp.similar(1, k=9, scoring="balanced")
    assert r.similarity.between(0, 1).all()


# ---------------------------------------------------------------- eligibility
def noteless(i, n=50, **kw):
    return wine(i, aromas=(), n=n, **kw)


def base():
    return [wine(i) for i in range(1, 6)]


def test_wine_without_notes_can_be_recommended_but_below_an_equal_wine_with_notes():
    fp = build(*base(), noteless(9), *filler())
    r = fp.similar(1, k=5, scoring="balanced").set_index("wine_id")
    assert r.index[-1] == 9 and r.match[9].endswith("(no tasting notes)") and r.shared_flavors[9] == ""
    assert "no tasting notes" not in r.match[2]


@pytest.mark.parametrize("kw", [{"n": 19}, {"region": None}, {"grapes": None}, {"color": None}])
def test_too_little_reliable_information_is_not_eligible(kw):
    unnamed = [wine(i, None) for i in range(30, 36)]  # so a "Red Blend" profile exists to borrow
    fp = build(*base(), *unnamed, noteless(9, **kw), *filler())
    assert 9 not in ids(fp.similar(1, k=50, scoring="balanced"))


@pytest.mark.parametrize("name", ["Red Blend", "Red", "Rhone Syrah 2015"])
def test_wine_without_notes_needs_a_name_that_identifies_it(name):
    fp = build(*base(), noteless(9, name=name), noteless(10, name="Les Pierres"), wine(11, name=name), *filler())
    got = ids(fp.similar(1, k=50, scoring="balanced"))
    assert 9 not in got and {10, 11} <= set(got)


def test_expansion_is_a_setting(monkeypatch):
    fp = build(*base(), noteless(9), *filler())
    assert 9 not in ids(fp.similar(1, k=50, **use(monkeypatch, expand=False)))
    assert 9 not in ids(fp.similar(1, k=50, scoring="balanced", own_profiles_only=True))


def test_wine_without_notes_is_never_called_similar_in_taste():
    fp = build(*base(), noteless(9), *[wine(i, "Malbec", "Cahors") for i in (20, 21, 22)], *filler())
    assert not fp.similar(20, k=50, scoring="balanced").match.str.contains("Similar taste \\(no").any()


# ---------------------------------------------------------------- filters, style, exclusion
@pytest.mark.parametrize("cfg", list(CONFIGS))
def test_filters_hold(cfg):
    ws = [wine(1, price=30), wine(2, price=10), wine(3, price=40), wine(4), wine(5, color="White", price=10), noteless(9, price=10), noteless(10), *filler()]
    fp = build(*ws)
    r = fp.similar(1, k=50, max_price=20, scoring=cfg)
    assert 2 in ids(r) and not {3, 4, 5, 10} & set(ids(r))
    assert ids(fp.similar(1, k=50, min_price=35, scoring=cfg)) == [3]
    assert 1 not in ids(fp.similar(1, k=50, scoring=cfg))
    assert 2 not in ids(fp.similar(1, k=50, exclude_wine_ids=[2], scoring=cfg))
    assert set(fp.similar(1, k=50, scoring=cfg).color) == {"Red"}


def test_other_style_ranks_below_and_can_be_dropped():
    fp = build(wine(1), wine(2, style="Sparkling"), wine(3), wine(4, aromas=CHERRY[:3] + ("mint",)), *filler())
    assert ids(fp.similar(1, k=3, scoring="balanced"))[-1] == 2
    assert 2 not in ids(fp.similar(1, k=50, same_style_only=True, scoring="balanced"))


def test_nothing_matches_gives_an_empty_list():
    fp = build(*base(), *filler())
    assert fp.similar(1, k=5, max_price=1, scoring="balanced").empty


# ---------------------------------------------------------------- duplicates and full lists
@pytest.mark.parametrize("a, b, same", [
    (("Château X", "Rosé 2015"), ("Domaine X", "Le Rosé"), True),
    (("X", "Reserve Syrah"), ("X", "Reserve"), True),
    (("X", "Reserve"), ("X", "Grand Reserve"), False),
    (("X", "Whispering Angel"), ("X", "The Palm by Whispering Angel"), False),
    (("X", "Reserve"), ("Y", "Reserve"), False)])
def test_name_identity(a, b, same):
    assert (name_identity(*a, "Rhone", ["Syrah"]) == name_identity(*b, "Rhone", ["Syrah"])) is same


def test_duplicates_and_the_query_wine_under_another_listing_are_left_out():
    fp = build(wine(1, name="Reserve", winery="Chateau X"), wine(2, name="Reserve 2015", winery="X"),
               wine(3, name="Cuvee", winery="Yonne"), wine(4, name="La Cuvee Rouge", winery="Domaine Yonne"), *filler())
    got = ids(fp.similar(1, k=50, scoring="balanced"))
    assert 2 not in got and len({3, 4} & set(got)) == 1


def test_different_grapes_from_one_producer_are_not_duplicates():
    fp = build(wine(1), wine(2, "Syrah", name="Syrah", winery="Y"), wine(3, "Merlot", name="Merlot", winery="Y"), *filler())
    assert {2, 3} <= set(ids(fp.similar(1, k=50, scoring="balanced")))


def test_one_producer_is_limited_unless_the_list_would_be_short():
    same = [wine(i, winery="Big") for i in range(2, 8)]
    fp = build(wine(1), *same, *[wine(i) for i in range(10, 14)], *filler(n=3))
    got = ids(fp.similar(1, k=6, scoring="balanced"))
    assert len(got) == 6 and len([i for i in got if i < 8]) == 2
    assert len(fp.similar(1, k=13, scoring="balanced")) == 13


def test_list_is_full_even_behind_many_duplicates():
    dupes = [wine(i, name="Same", winery="Dup") for i in range(100, 500)]
    fp = build(wine(1), *dupes, *[wine(i, "Malbec", "Cahors", aromas=OTHER) for i in range(2, 12)])
    r = fp.similar(1, k=8, scoring="balanced")
    assert len(r) == 8 and r.winery.is_unique


def test_scanned_label_query_uses_grape_and_region():
    fp = build(*base(), *[wine(i, "Malbec", "Cahors") for i in (20, 21, 22)], *filler())
    vec, _ = fp.profile_for("Red", "Malbec", "France", "Cahors")
    assert set(ids(fp.similar(vector=vec, k=3, color="Red", region="Cahors", grapes="Malbec", scoring="balanced"))) == {20, 21, 22}


# ---------------------------------------------------------------- fallback
def test_default_and_environment_switch(monkeypatch):
    monkeypatch.delenv("WINE_SCORING", raising=False)
    assert scoring.active() == scoring.DEFAULT == "balanced"
    monkeypatch.setenv("WINE_SCORING", "original")
    assert scoring.active() == "original"
    monkeypatch.setenv("WINE_SCORING", "typo")
    assert scoring.active() == "balanced"


def test_original_is_selected_by_environment_or_by_local_share(monkeypatch):
    fp = build(*base(), noteless(9), *[wine(i, "Malbec", "Cahors") for i in range(20, 26)], *filler())
    want = fp.similar(1, k=8, scoring="original")
    assert 9 not in ids(want)
    monkeypatch.setenv("WINE_SCORING", "original")
    pd.testing.assert_frame_equal(fp.similar(1, k=8), want)
    monkeypatch.delenv("WINE_SCORING")
    pd.testing.assert_frame_equal(fp.similar(1, k=8, local_share=0.4), want)
    assert ids(fp.similar(1, k=8)) == ids(fp.similar(1, k=8, scoring="balanced"))


def test_ranking_changes_nothing_in_the_profiles():
    fp = build(*base(), noteless(9), *filler())
    v, m = fp.vectors.copy(), fp.meta.copy()
    fp.similar(1, k=5, scoring="balanced")
    assert np.array_equal(v, fp.vectors) and m.equals(fp.meta)


def test_recommender_rows_still_build():
    fp = build(*base(), noteless(9), *filler())
    rec = WineRecommender.__new__(WineRecommender)
    rec.fp = fp
    rows = [rec._pick_row(r) for r in fp.similar(1, k=5, scoring="balanced").itertuples()]
    assert rows[-1]["shared_flavors"] == [] and all(0 <= r["similarity_pct"] <= 100 for r in rows)
