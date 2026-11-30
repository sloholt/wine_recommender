"""The data a wine card in the frontend needs, in one fixed shape.

Every key is always present; what is not known is null or an empty list, never a guess.
Details the saved profiles do not hold (own name, vintages, structure, tasting-note
counts, rating sources) are read from the database, read-only; without the database
those fields are null and everything else still works.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from typing import Iterable, Optional

import numpy as np

from wine_recommender.database import connection
from wine_recommender.recommend import explain as ex
from wine_recommender.recommend.grapes import grape_list, variety_text
from wine_recommender.recommend.scoring import CONFIGS, active, words
from wine_recommender.pricing.rules import STANDARD_ML, price_info

LOG = logging.getLogger(__name__)
STRUCTURE = {"body": (1, 5), "acidity": (1, 3), "tannin": (1, 5), "sweetness": (1, 4), "finish": (1, 5)}
SIZE_STATUS = {"recorded": "verified", "title": "from_title", "assumed": "assumed", "mixed": "partly_assumed"}


def clean(value):
    """A plain JSON value; NaN, NaT and blank text become None."""
    if value is None or value != value or (isinstance(value, str) and not value.strip()):
        return None
    return value.item() if isinstance(value, np.generic) else value


# ---- database details -------------------------------------------------------------
def load_details(wine_ids: Iterable[int]) -> dict:
    """{wine_id: {...}} from the database (read-only), or {} if it cannot be read."""
    ids = json.dumps([int(i) for i in wine_ids])
    path = connection.DATABASE_PATH
    try:
        conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True, timeout=2)
    except sqlite3.Error as e:
        LOG.warning("wine details unavailable: %s", e)
        return {}
    here = "wine_id IN (SELECT value FROM json_each(?))"
    try:
        conn.row_factory = sqlite3.Row
        q = lambda sql: conn.execute(sql, (ids,)).fetchall()
        out = {r["wine_id"]: {"name": r["name"], "abv": r["abv"], "vintages": [], "structure": {}, "notes": 0, "aromas": [], "ratings": []}
               for r in q(f"SELECT wine_id, name, abv FROM wines WHERE {here}")}
        for r in q(f"SELECT wine_id, vintage FROM wine_vintages WHERE vintage IS NOT NULL AND {here} ORDER BY vintage"):
            out[r["wine_id"]]["vintages"].append(r["vintage"])
        for r in q(f"SELECT * FROM wine_sensory WHERE {here}"):
            out[r["wine_id"]]["structure"] = {k: r[k] for k in STRUCTURE}
        for r in q(f"SELECT wine_id, COUNT(DISTINCT tasting_note) n FROM wine_sources WHERE TRIM(COALESCE(tasting_note, '')) <> '' AND {here} GROUP BY 1"):
            out[r["wine_id"]]["notes"] = r["n"]
        for r in q(f"SELECT wine_id, aroma_name FROM wine_aromas WHERE {here} ORDER BY wine_id, intensity DESC, aroma_name"):
            out[r["wine_id"]]["aromas"].append(r["aroma_name"])
        for r in q(f"SELECT wine_id, source, scale, AVG(score) score, SUM(rating_count) n, COUNT(*) k FROM wine_ratings WHERE {here} GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"):
            out[r["wine_id"]]["ratings"].append(dict(r))
        return out
    except sqlite3.Error as e:
        LOG.warning("wine details unavailable: %s", e)
        return {}
    finally:
        conn.close()


def load_families() -> dict:
    """{aroma name: family}, e.g. 'redcurrant' -> 'Red fruit' ({} without the database)."""
    try:
        conn = sqlite3.connect(f"file:{connection.DATABASE_PATH.as_posix()}?mode=ro", uri=True, timeout=2)
        try:
            return dict(conn.execute("SELECT DISTINCT aroma_name, aroma_category FROM wine_aromas WHERE aroma_category IS NOT NULL"))
        finally:
            conn.close()
    except sqlite3.Error as e:
        LOG.warning("aroma families unavailable: %s", e)
        return {}


# ---- one wine ---------------------------------------------------------------------
def evidence(fp, row: int, details: Optional[dict]) -> str:
    has_notes = bool(details["notes"]) if details else bool(fp._has_review[row])
    n = len(details["aromas"]) if details else int(fp._n_aromas[row])
    if has_notes:
        return ex.NOTES if fp._own[row] and n >= ex.SPARSE_AROMAS else ex.SPARSE
    if fp._own[row]:  # flavors recorded without any written note
        return ex.COMMUNITY if n >= ex.SPARSE_AROMAS else ex.SPARSE
    return ex.INFERRED


def facts(fp, row: int, details: Optional[dict]) -> ex.Facts:
    m = fp.meta.iloc[row]
    return ex.Facts(grapes=grape_list(m["grapes"]), region=clean(m["region"]), country=clean(m["country"]), color=clean(m["color"]),
                    style=clean(m["style_group"]), winery=clean(m["winery"]), evidence=evidence(fp, row, details))


def pricing(m) -> dict:
    """price_info() laid out for a card; every amount and label comes from it."""
    info = price_info(m)
    now, old = info["current"], info["historical"]
    out = {"text": info["text"], "status": "unavailable", "is_current": info["is_current"], "amount": None, "low": None, "high": None,
           "currency": None, "bottle_ml": None, "bottle_size_status": "unknown", "records": None, "vintage_from": None,
           "vintage_to": None, "observed_at": None, "retailer": None, "source_url": None}
    if now:
        out.update(status="current", amount=now["amount"], low=now["amount"], high=now["amount"], currency=now["currency"],
                   bottle_ml=now["bottle_ml"], bottle_size_status="verified", vintage_from=now["vintage"], vintage_to=now["vintage"],
                   observed_at=now["observed_at"], retailer=now["retailer"], source_url=now["source_url"])
    elif old:
        size = SIZE_STATUS.get(old["bottle_size_basis"], "unknown" if old["bottle_size_basis"] == "unknown" else "assumed")
        conflicting = old["status"] == "conflicting"
        out.update(status="conflicting" if conflicting else "historical", amount=None if conflicting else old["typical_usd"],
                   low=old["low_usd"], high=old["high_usd"], currency="USD", records=old["records"],
                   bottle_ml=old["bottle_ml"] or (STANDARD_ML if size in ("assumed", "partly_assumed") else None),
                   bottle_size_status=size, vintage_from=old["vintage_from"], vintage_to=old["vintage_to"])
    elif clean(m["hist_status"]) == "suspect":
        out["status"] = "unreliable"
    return out


def display_name(title, winery) -> Optional[str]:
    """The title, with the producer in front when the source left it out."""
    title, winery = clean(title), clean(winery)
    return f"{winery} {title}" if title and winery and not words(winery) & words(title) else title or winery


def card(fp, row: int, details: Optional[dict]) -> dict:
    """identity, characteristics, ratings and pricing of one wine."""
    m = fp.meta.iloc[row]
    cfg = CONFIGS[active()]
    ev = evidence(fp, row, details)
    years = details["vintages"] if details else None
    structure = (details or {}).get("structure") or {}
    inferred = ev == ex.INFERRED or not fp._own[row]
    return {
        "identity": {
            "wine_id": int(m["wine_id"]), "name": clean((details or {}).get("name")), "display_name": display_name(m["title"], m["winery"]),
            "producer": clean(m["winery"]),
            # An entry usually covers many years; a single vintage only when just one is recorded.
            "vintage": years[0] if years and len(years) == 1 else None,
            "vintages": {"from": years[0] if years else None, "to": years[-1] if years else None, "count": len(years) if years is not None else None},
            "country": clean(m["country"]), "region": clean(m["region"]),
            "appellation": None,  # not recorded separately from the region
            "color": clean(m["color"]), "style": clean(m["style_group"]), "variety": variety_text(clean(m["variety"]), clean(m["grapes"])),
            "grapes": grape_list(m["grapes"]), "abv": clean((details or {}).get("abv")),
        },
        "characteristics": {
            "flavor_source": ev, "flavor_is_inferred": bool(inferred),
            "documented_flavors": list(details["aromas"])[:8] if details else ([] if inferred else [str(f) for f in m["flavors"]][:8]),
            "inferred_flavors": [str(f) for f in m["flavors"]][:6] if inferred else [],
            "has_tasting_notes": bool(details["notes"]) if details else bool(fp._has_review[row]),
            "tasting_note_count": details["notes"] if details else None,
            "structure": {k: {"value": clean(structure.get(k)), "min": s[0], "max": s[1], "used_in_score": k != "acidity" or cfg is None or cfg.acidity > 0} for k, s in STRUCTURE.items()},
        },
        "ratings": {
            "user_rating": _round(m["user_score"], 2), "user_rating_scale": 5 if clean(m["user_score"]) is not None else None,
            "user_rating_count": int(clean(m["n_user_ratings"]) or 0) or None,
            "critic_rating": _round(m["critic_score"], 1), "critic_rating_scale": 100 if clean(m["critic_score"]) is not None else None,
            "critic_review_count": int(clean(m["n_critic_reviews"]) or 0) or None,
            "sources": [{"source": r["source"], "type": "user" if r["scale"] == 5 else "critic", "score": round(r["score"], 2), "scale": r["scale"],
                         "count": r["n"] if r["scale"] == 5 else r["k"]} for r in (details or {}).get("ratings", [])],
        },
        "pricing": pricing(m),
    }


def _round(value, digits):
    value = clean(value)
    return None if value is None else round(float(value), digits)


# ---- one recommendation -----------------------------------------------------------
def region_match(fp, region_key: str, country_key: str, row: int) -> str:
    here, there = fp._region[row], fp._country[row]
    if not region_key and not country_key:
        return "unknown"
    same_country = bool(country_key) and there == country_key
    if region_key and here and (same_country or not country_key):
        if here == region_key:
            return "same"
        if here in fp._related_regions(region_key):
            return "related"
    if same_country:
        return "country"
    return "none" if there else "unknown"


def supported_shared_flavors(fp, query_row: Optional[int], q: ex.Facts, row: int, c: ex.Facts, limit: int = 12) -> list:
    """Flavors recorded for both wines, strongest first; none if either is inferred or sparse."""
    direct = (ex.NOTES, ex.COMMUNITY)
    if query_row is None or q.evidence not in direct or c.evidence not in direct:
        return []
    n = fp._n_aroma
    strength = fp.vectors[query_row, :n] * fp.vectors[row, :n]
    order = np.argsort(-strength, kind="stable")[:limit]
    return [str(fp._aroma_names[i]) for i in order if strength[i] > 0]


def components(r, name: str) -> Optional[dict]:
    """The parts the ranking used for this wine, 0-100. None: not part of this comparison."""
    cfg = CONFIGS[name]
    if cfg is None:
        return None
    raw = {"flavor": r.flavor_score, "grape": r.grape_score, "region": r.region_score}
    used = {k: getattr(cfg, k) for k, v in raw.items() if clean(v) is not None}
    total = sum(used.values())
    return {k: {"score": round(100 * float(v), 1) if k in used else None, "weight": round(used[k] / total, 4) if k in used else None}
            for k, v in raw.items()}


def score_info(name: str) -> dict:
    cfg = CONFIGS[name]
    if cfg is None:
        about, weights = "Similarity of the recorded flavor profiles and review words", {"flavor": 1.0, "grape": 0.0, "region": 0.0}
    else:
        about = "Combines flavor, grape and region similarity to the reference wine"
        weights = {"flavor": cfg.flavor, "grape": cfg.grape, "region": cfg.region}
    return {"label": "Similarity score", "min": 0, "max": 100, "method": name, "weights": weights,
            "description": f"{about}. It is not a probability that you will like the wine, and not a measure of how much "
                           "data supports it; compare scores within one list only."}
