"""Grape synonyms, blend display."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from wine_recommender.catalog.identify import WineIdentifier
from wine_recommender.pricing.rules import PRICE_COLS
from wine_recommender.recommend.flavor_profiles import META_COLS, SENSORY_COLS, build_profiles
from wine_recommender.recommend.grapes import canonical_grape, grape_list, variety_text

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
