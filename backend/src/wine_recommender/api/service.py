"""What the web frontend calls: JSON in, JSON out, and an error object instead of an exception.

    api = WineService(WineRecommender())
    api.search("tignanello")                 -> matched wine or candidates
    api.wine(22902)                          -> one wine card
    api.recommend(22902, k=5, max_price=40)  -> reference, recommendations, score_info

Needs no language model and no network. Errors: {"error": {"code", "message"}}.
"""

from __future__ import annotations

import logging
import math
from typing import Optional

from wine_recommender.recommend.recommender import MAX_K, WineRecommender

LOG = logging.getLogger(__name__)
MAX_TEXT = 200


class BadRequest(ValueError):
    pass


def _error(code: str, message: str) -> dict:
    return {"error": {"code": code, "message": message}}


def _safe(func):
    def call(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except BadRequest as e:
            return _error("bad_request", str(e))
        except KeyError:
            return _error("not_found", "No wine with that id.")
        except ValueError as e:
            return _error("bad_request", str(e))
        except Exception:  # details stay in the log, not in the response
            LOG.exception("request failed")
            return _error("internal", "Something went wrong.")
    return call


def _id(value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value != int(value):
        raise BadRequest("wine_id must be a whole number.")
    return int(value)


def _price(value, name) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise BadRequest(f"{name} must be a positive number.")
    return float(value)


class WineService:
    def __init__(self, rec: WineRecommender):
        self.rec = rec
        self.search = _safe(self._search)
        self.wine = _safe(self._wine)
        self.recommend = _safe(self._recommend)

    def _search(self, text: str) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise BadRequest("Type a wine or producer name.")
        found = self.rec.identify_text(text[:MAX_TEXT])
        cards = self.rec.cards([c["wine_id"] for c in found["candidates"]] + ([found["wine_id"]] if found["matched"] else []))
        return {"matched": found["matched"], "wine": cards.get(found["wine_id"]) if found["matched"] else None,
                "candidates": [] if found["matched"] else [cards[c["wine_id"]] for c in found["candidates"]], "message": found["note"]}

    def _wine(self, wine_id) -> dict:
        wine_id = _id(wine_id)
        return self.rec.cards([wine_id])[wine_id]

    def _recommend(self, wine_id, k=5, max_price=None, min_price=None, color=None, style=None, country=None) -> dict:
        if isinstance(k, bool) or not isinstance(k, (int, float)) or not 1 <= k <= MAX_K:
            raise BadRequest(f"k must be from 1 to {MAX_K}.")
        r = self.rec.recommend(wine_id=_id(wine_id), k=int(k), max_price=_price(max_price, "max_price"),
                               min_price=_price(min_price, "min_price"), color=color, style=style, country=country)
        card = ("identity", "characteristics", "ratings", "pricing")
        return {"reference": {key: r["reference"][key] for key in card},
                "recommendations": [{key: p[key] for key in (*card, "recommendation")} for p in r["recommendations"]],
                "score_info": r["score_info"], "price_filter": r.get("price_filter"), "message": r.get("note")}
