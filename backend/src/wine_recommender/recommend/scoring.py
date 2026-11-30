"""How similar() ranks wines. Nothing here is baked into the saved profiles.

    score = (flavor * F + grape * G + region * R) / (flavor + grape + region)

F  flavor similarity (aromas, categories, structure, review words), multiplied by how
   much tasting evidence the candidate has: n / (n + evidence) for n aromas, or
   ``borrowed`` when it has none and only borrows its group's average profile
G  grapes in common / grapes in either wine; at least ``main_grape`` when both are labelled
   with the same grape (a Cabernet listed alone and a Cabernet-led blend)
R  1 same region, ``related_region`` for one named inside the other, ``same_country``

Something a candidate lacks counts 0, so missing data never raises a score. A part the
QUERY lacks is left out for every candidate alike.

To go back to the original ranking: set WINE_SCORING=original before starting the app.
"""

from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass


@dataclass(frozen=True)
class Scoring:
    flavor: float
    grape: float
    region: float
    main_grape: float = 0.6  # 0 = off
    related_region: float = 0.8
    same_country: float = 0.25
    acidity: float = 0.0  # weight of the acidity value (sources do not agree on it)
    common_aroma: float = 0.10  # aromas on more than this share of wines count less; 1 = off
    evidence: float = 1.0  # see F; 0 = off
    borrowed: float = 0.5
    expand: bool = True  # also consider wines without tasting notes ...
    expand_min_ratings: int = 20  # ... that this many people rated
    per_winery: int = 2  # more from one winery only when the list would be short


CONFIGS = {
    "balanced": Scoring(flavor=0.55, grape=0.25, region=0.20),
    "attributes": Scoring(flavor=0.40, grape=0.30, region=0.30),
    "original": None,  # flavor only, with a fixed share of slots for region / grape matches
}
DEFAULT = "balanced"


def active() -> str:
    name = os.environ.get("WINE_SCORING", "").strip().lower() or DEFAULT
    return name if name in CONFIGS else DEFAULT


# Words that do not tell two wines of one producer apart.
_FILLER = set("""the le la les l de du des d di del della and et y of by chateau domaine domaines estate winery wines
    wine cellars cellar vineyards bodega bodegas cantina tenuta maison weingut rose rosado rosato red white rouge
    blanc rosso bianco tinto blanco blend""".split())


def words(text) -> frozenset:
    t = unicodedata.normalize("NFKD", text if isinstance(text, str) else "")
    t = "".join(c for c in t if not unicodedata.combining(c)).lower()
    return frozenset(w for w in re.sub(r"[^a-z0-9]+", " ", t).split() if not re.fullmatch(r"(19|20)\d\d", w))


def name_identity(winery, name, region, grapes: list) -> tuple:
    """(producer, name) with words that do not identify the wine removed."""
    producer = words(winery) - _FILLER or words(winery)
    skip = producer | _FILLER | words(region) | words(" ".join(grapes))
    return producer, words(name) - skip
