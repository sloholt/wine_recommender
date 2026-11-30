"""Why a wine was recommended, in one or two sentences, from recorded evidence only.

No language model and no randomness: the same evidence always gives the same text.
A flavor is mentioned only when BOTH wines have it documented and neither rests on
sparse notes. Popularity, ratings and prices are never used as reasons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

SPARSE_AROMAS = 4  # fewer documented flavors than this: no claim about taste

# How a wine's flavors are known
NOTES, SPARSE, COMMUNITY, INFERRED, UNKNOWN = (
    "tasting_notes", "limited_tasting_notes", "community_flavor_profile", "inferred_from_similar_wines", "unknown")

DEMONYM = {
    "France": "French", "Italy": "Italian", "Spain": "Spanish", "Portugal": "Portuguese", "Germany": "German", "Austria": "Austrian",
    "Greece": "Greek", "Chile": "Chilean", "Argentina": "Argentine", "Australia": "Australian", "Brazil": "Brazilian",
    "Canada": "Canadian", "Hungary": "Hungarian", "Israel": "Israeli", "Mexico": "Mexican", "Switzerland": "Swiss",
    "Romania": "Romanian", "Uruguay": "Uruguayan", "South Africa": "South African", "United States": "American"}

# Families whose name describes the taste by itself; in the others the notes differ too much.
FAMILY = {"Black fruit": "black fruit", "Red fruit": "red fruit", "Citrus": "citrus", "Stone fruit": "stone fruit",
          "Orchard fruit": "orchard fruit", "Tropical fruit": "tropical fruit", "Floral": "floral", "Mineral": "mineral"}
NOT_FRUIT = {"coconut"}  # filed under tropical fruit, but in wine it comes from oak
VAGUE = {"spice", "herbs", "earth", "minerals", "flowers", "wood", "fruit"}


@dataclass
class Facts:
    """What is recorded about one wine (or a scanned label)."""
    grapes: list = field(default_factory=list)
    region: Optional[str] = None
    country: Optional[str] = None
    color: Optional[str] = None
    style: Optional[str] = "Still"
    winery: Optional[str] = None
    evidence: str = UNKNOWN


def join(items) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _a(text: str) -> str:
    return ("An " if text[:1].lower() in "aeiou" else "A ") + text


def flavor_terms(shared: list, family_of: dict, limit: int = 2) -> list:
    """Shared flavors (strongest first) without near-repeats: one term per family, named
    as the family when several of its members are shared. Vague words are dropped."""
    groups: dict = {}
    for name in shared:
        family = family_of.get(name) if name not in NOT_FRUIT else None
        groups.setdefault(family or name, []).append(name)
    terms = []
    for family, names in groups.items():
        if len(names) > 1 and family in FAMILY:
            terms.append(FAMILY[family])
        else:
            named = [n for n in names if n not in VAGUE]
            if named:
                terms.append(named[0])
    return terms[:limit]


def noun(color, style) -> str:
    word = {"Red": "red", "White": "white", "Rosé": "rosé", "Orange": "orange wine"}.get(color, "wine")
    if style in (None, "Still"):
        return word
    return f"{style.lower()} {word}" if style == "Sparkling" else f"{style.lower()} {'wine' if word == 'wine' else word}"


def shared_grapes(q: Facts, c: Facts) -> list:
    return [g for g in c.grapes if g in q.grapes]


def explain(q: Facts, c: Facts, region_match: str, shared_flavors: list, family_of: dict) -> str:
    """``region_match``: 'same', 'related', 'country', 'none' or 'unknown'."""
    both = shared_grapes(q, c)
    same_set = bool(both) and set(q.grapes) == set(c.grapes)
    kind = noun(c.color, c.style)
    if same_set and len(both) == 1 and c.style in (None, "Still"):
        kind = both[0] + (" rosé" if c.color == "Rosé" else "")
    place = c.region or DEMONYM.get(c.country) or c.country or ""
    if region_match == "country" and c.country in DEMONYM:
        place = DEMONYM[c.country]
    thing = f"{place} {kind}".strip()
    first = f"Another {thing}" if region_match == "same" else _a(thing)
    if not c.region and not c.country:
        first = _a(kind)

    parts = []
    if c.winery and q.winery and c.winery == q.winery:
        parts.append("from the same producer")
    if region_match == "related":
        parts.append("from a related region")
    elif region_match == "country":
        parts.append(f"from {c.region}" if c.region and c.region != c.country else "from the same country")
    elif region_match == "none" and c.country and c.region and c.region != c.country:
        parts.append(f"from {c.country}")
    if same_set and len(both) == 1:
        if kind == noun(c.color, c.style):
            parts.append(f"made from the same grape, {both[0]}")
        elif region_match in ("none", "country", "related"):
            parts.append("the same grape variety")
    elif same_set:
        parts.append(f"listing the same grapes: {join(both[:3])}" if len(both) <= 3
                     else f"listing the same {len(both)} grapes, including {join(both[:2])}")
    elif both:
        if len(both) == 1:
            parts.append(f"sharing the {both[0]} grape")
        else:
            parts.append(f"with overlapping {join(both[:3])} grapes")
    elif q.grapes and c.grapes:
        parts.append(f"though made from different grapes ({join(c.grapes[:2])}{' and others' if len(c.grapes) > 2 else ''})")
    if (q.style or "Still") != (c.style or "Still"):
        parts.append(f"though {(c.style or 'Still').lower()} rather than {(q.style or 'Still').lower()}")
    elif q.color and c.color and q.color != c.color:
        parts.append(f"though {c.color.lower()} rather than {q.color.lower()}")
    sentence = first
    if parts:
        lead, rest = parts[0], parts[1:]
        comma = not lead.startswith(("from", "with", "made", "sharing", "listing"))
        sentence += (", " if comma else " ") + ", ".join([lead, *rest])
    sentence += "."

    direct = {NOTES, COMMUNITY}
    terms = flavor_terms(shared_flavors, family_of) if q.evidence in direct and c.evidence in direct else []
    if terms:
        second = (f"Tasting notes for both describe {join(terms)} flavors." if c.evidence == q.evidence == NOTES
                  else f"Their documented flavor profiles share {join(terms)} flavors.")
    elif c.evidence == INFERRED:
        second = "Individual tasting notes are unavailable."
    elif c.evidence == SPARSE:
        second = "Its tasting information is limited."
    elif not c.grapes:
        second = "Its grape varieties are not recorded."
    else:
        second = ""
    return f"{sentence} {second}".strip()


def limitations(q: Facts, c: Facts, price_status: str) -> list:
    """Short notes about missing or weak data, worst first."""
    out = []
    if c.evidence == INFERRED:
        out.append({"code": "no_tasting_notes", "text": "Individual tasting notes are unavailable; flavor is estimated from similar wines."})
    elif c.evidence == SPARSE:
        out.append({"code": "limited_tasting_notes", "text": "Tasting information is limited, so flavor similarity is less certain."})
    elif c.evidence == COMMUNITY:
        out.append({"code": "community_flavor_profile", "text": "Flavors come from a community taste profile, not written tasting notes."})
    if q.evidence in (INFERRED, SPARSE, UNKNOWN):
        out.append({"code": "reference_flavor_limited", "text": "The reference wine has little or no tasting information of its own."})
    if not c.grapes:
        out.append({"code": "grapes_unknown", "text": "Grape varieties are not recorded."})
    if not c.region:
        out.append({"code": "region_unknown", "text": "Region is not recorded."})
    text = {"unavailable": "No price on record.", "unreliable": "No reliable price on record.",
            "conflicting": "Past prices conflict.", "historical": "Price is historical, not current."}.get(price_status)
    if text:
        out.append({"code": f"price_{price_status}", "text": text})
    return out
