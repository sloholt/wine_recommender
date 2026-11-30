"""Identify a wine: an extracted label record or a typed name -> a wine in the catalog.

The catalog is the flavor-profile metadata (every wine in the database), searched
with RapidFuzz. A match is accepted only when it is clearly better than the next
different wine; otherwise the closest candidates are returned so the user can pick.
A label that matches nothing is still usable: its color, style, grape and region
give a typical profile (FlavorProfiles.profile_for), so the app can recommend
anyway.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from rapidfuzz import fuzz, process

from wine_recommender.recommend.flavor_profiles import FlavorProfiles, _norm_text
from wine_recommender.pricing.rules import price_info
from wine_recommender.recommend.grapes import grape_list, variety_text
from wine_recommender.recommend.review_text import name_words

# Thresholds (0-100 RapidFuzz scores).
LABEL_ACCEPT = 82  # combined producer + wine-name score for a label match
PRODUCER_MIN = 80  # the producer must match this well when the label names one
TEXT_ACCEPT = 75  # typed-name score
MARGIN = 3  # best must beat the next *different* wine by this much
ONE_WORD_MARGIN = 5  # stricter for one-word queries
OCR_MIN_DISTINCT = 2  # distinctive words a wine needs to be identified from OCR text alone
OCR_COMMON_DF = 300  # a word in this many catalog names is too common to identify a wine
# Words saying what kind of producer it is: often left off a label or listing, so
# they are ignored when comparing label text with a catalog name.
PRODUCER_TYPE_WORDS = {
    "chateau", "domaine", "domaines", "estate", "estates", "winery", "wines", "wine",
    "vineyard", "vineyards", "cellars", "cellar", "bodega", "bodegas", "cantina", "tenuta",
    "weingut", "maison", "quinta", "family", "vina", "the", "and", "les", "del", "della",
}
# Words that tell one producer's wines apart (Brut Rosé vs Reserve): they must be
# on the label when the catalog name has them, but they identify no wine alone.
QUALIFIER_WORDS = {
    "reserve", "reserva", "riserva", "grand", "cru", "rose", "rosado", "rosato", "blanc",
    "bianco", "blanco", "rouge", "rosso", "tinto", "red", "white", "brut", "sparkling",
    "vintage", "selection", "classic", "cuvee", "extra", "dry", "sec", "demi", "nature",
}
N_CANDIDATES = 40  # fuzzy hits examined per query


@dataclass
class Identification:
    matched: bool
    wine_id: Optional[int] = None
    wine: Optional[dict] = None  # summary of the matched wine
    candidates: list = field(default_factory=list)  # closest wines when not matched
    note: Optional[str] = None

    def to_dict(self) -> dict:
        return {"matched": self.matched, "wine_id": self.wine_id, "wine": self.wine,
                "candidates": self.candidates, "note": self.note}


class WineIdentifier:
    def __init__(self, profiles: FlavorProfiles):
        self.fp = profiles
        meta = profiles.meta
        self._winery = meta["winery"].map(_norm_text).to_numpy()
        # Published titles carry "(Region)" and vintages: drop both for matching.
        titles = meta["title"].fillna("").str.replace(r"\([^()]*\)", " ", regex=True)
        self._title = titles.map(_norm_text).to_numpy()
        # The wine's own name = title words that are not the producer's or a year.
        self._name = np.array([
            " ".join(w for w in t.split() if w not in set(wy.split()) and not w.isdigit())
            for t, wy in zip(self._title, self._winery)
        ], dtype=object)
        # One searchable string per wine: producer + title.
        self._search = [f"{w} {t}" for w, t in zip(self._winery, self._title)]
        # Each wine's identifying words (producer + name), for matching OCR text.
        self._label_words = [
            frozenset(w for w in f"{wy} {n}".split()
                      if len(w) > 2 and not w.isdigit() and w not in PRODUCER_TYPE_WORDS)
            for wy, n in zip(self._winery, self._name)
        ]
        # Words too common to identify a wine by themselves: grapes, qualifiers,
        # and any word found in many catalog names ("provence", "napa").
        df = Counter(w for ws in self._label_words for w in ws)
        self._common_words = (
            QUALIFIER_WORDS
            | name_words(meta["variety"])
            | name_words(g for gs in meta["grapes"].dropna() for g in str(gs).split("|"))
            | {w for w, n in df.items() if n >= OCR_COMMON_DF}
        )

    def _name_score(self, words: str, row: int) -> float:
        """How well ``words`` match the wine's own name: all words present
        (token_set) AND nothing much else in the name (token_sort), so
        'whispering angel' prefers 'Whispering Angel' over 'The Palm by
        Whispering Angel'. An empty name and empty words count as a match."""
        name = self._name[row] or self._title[row]
        if not words:
            return 100.0 if not self._name[row] else 0.0
        return 0.5 * fuzz.token_set_ratio(words, name) + 0.5 * fuzz.token_sort_ratio(words, name)

    # ---- public
    def summary(self, row: int) -> dict:
        """What the app shows (and the agent may say) about one wine."""
        m = self.fp.meta.iloc[row]
        return {
            "wine_id": int(m["wine_id"]),
            "wine": m["title"],
            "winery": m["winery"],
            "variety": variety_text(m["variety"], m["grapes"]),
            "grapes": grape_list(m["grapes"]),
            "color": m["color"],
            "style": m["style_group"],
            "region": m["region"],
            "country": m["country"],
            "price": price_info(m),
            "critic_score": _num(m["critic_score"]),
            "user_rating": _num(m["user_score"]),
            # A borrowed profile says nothing about this wine itself.
            "flavors": list(m["flavors"])[:6] if m.get("profile_source") == "own" else [],
        }

    def from_label(self, label: dict) -> Identification:
        """Match an extracted label record (extract_label.to_label_record)."""
        producer = _norm_text(label.get("producer"))
        name = _norm_text(label.get("wine_name"))
        variety = _norm_text(label.get("variety"))
        if not (producer or name):
            return Identification(False, note="The label gave no producer or wine name.")

        # The label's wine name plus its grape when the name doesn't already say it
        # ("Amelia" + "Chardonnay" -> matches "Amelia Chardonnay").
        target = " ".join(dict.fromkeys(f"{name} {variety}".split())) if name else variety
        query = " ".join(p for p in (producer, target) if p)
        hits = process.extract(query, self._search, scorer=fuzz.token_set_ratio,
                               limit=N_CANDIDATES)
        scored = []
        for _, _, row in hits:
            producer_score = fuzz.token_set_ratio(producer, self._winery[row]) if producer else 60
            if producer and producer_score < PRODUCER_MIN:
                continue
            words = " ".join(w for w in target.split() if w not in set(self._winery[row].split()))
            score = 0.5 * producer_score + 0.5 * self._name_score(words, row)
            score += self._agreement(row, label)
            scored.append((score, row))
        return self._decide(scored, LABEL_ACCEPT, note_unmatched=(
            "This label isn't in the catalog; recommending from its grape, region and color."))

    def from_text(self, text: str) -> Identification:
        """Match a typed wine name ('Whispering Angel', 'Opus One 2015')."""
        query = _norm_text(text)
        if len([w for w in query.split() if len(w) > 2 and not w.isdigit()]) == 0:
            return Identification(False, note="Type a wine or producer name.")
        hits = process.extract(query, self._search, scorer=fuzz.token_set_ratio,
                               limit=N_CANDIDATES)
        # token_set_ratio finds titles containing the words; the name score then
        # prefers the wine whose own name is closest ("Opus One" itself over its
        # second wine "Overture", whose producer is also Opus One).
        scored = []
        for _, s, row in hits:
            winery_words = set(self._winery[row].split())
            words = " ".join(w for w in query.split() if w not in winery_words and not w.isdigit())
            scored.append((0.6 * s + 0.4 * self._name_score(words, row), row))
        result = self._decide(scored, TEXT_ACCEPT, note_unmatched="No confident match for that name.")
        if result.matched and len(query.split()) < 2 and len(result.candidates) > 1:
            # One word ("chardonnay") fits hundreds of wines: accept it only when it
            # clearly wins ("tignanello"), otherwise ask instead of guessing.
            top, second = (c["match_score"] for c in result.candidates[:2])
            if top - second < ONE_WORD_MARGIN:
                return Identification(False, candidates=result.candidates,
                                      note="That matches many wines - which one?")
        return result

    def from_ocr_text(self, text: str) -> Identification:
        """Match raw OCR text from a label (Cloud Vision), without Claude.

        Labels carry many extra words (appellation, ABV, slogans), so a wine
        counts as found when ALL of its distinctive producer + name words appear
        on the label - words that are not grapes, places, colors or generic
        ("Château", "Estate"), and at least OCR_MIN_DISTINCT of them. More
        distinctive words win ties ("Whispering Angel" over "Angel"). Anything
        less certain is left unmatched, so the app asks Claude to read the photo.
        """
        words = set(_norm_text(text).split())
        if len([w for w in words if len(w) > 2 and not w.isdigit()]) < 2:
            return Identification(False, note="No readable text on the label. Try a closer, sharper photo or type the name.")
        hits = process.extract(" ".join(sorted(words)), self._search,
                               scorer=fuzz.token_set_ratio, limit=N_CANDIDATES * 5)
        complete = {}  # word set -> best-documented wine with exactly those words
        for _, _, row in hits:
            # Every word of the wine's producer + name must be on the label - place,
            # grape and qualifier words included: "Rock" Angel is not Whispering
            # Angel, and a "Reserve" is not the Brut Rosé...
            own = self._label_words[row]
            if not own <= words:
                continue
            # ...and enough of them must be distinctive to trust a text-only match.
            if len(own - self._common_words) < OCR_MIN_DISTINCT:
                continue
            # The same words twice ("Opus One" / "Opus One 2006 Red") is one wine
            # listed twice: keep the listing with the most ratings.
            if own not in complete or self.fp._n_ratings[row] > self.fp._n_ratings[complete[own]]:
                complete[own] = row
        # Equally specific listings that differ only in common words or in part of
        # the producer's name are also one wine listed twice ("Veuve Clicquot ... La
        # Grande Dame Brut Rosé Champagne" / "Veuve Clicquot Ponsardin ... La Grande
        # Dame Brut Rosé"): keep the one with the most ratings.
        kept = []
        for own, row in sorted(complete.items(),
                               key=lambda kv: (-len(kv[0]), -self.fp._n_ratings[kv[1]])):
            if not any(len(own) == len(o) and self._same_wine_words(own, o, row, r) for o, r in kept):
                kept.append((own, row))
        # More matched words = more specific ("Amelia Chardonnay" over "Amelia"):
        # one extra word (3 points) is enough to win.
        scored = [(100 + 3 * min(len(own), 8), row) for own, row in kept]
        return self._decide(scored, 100, note_unmatched="The label text alone didn't identify the wine.")

    # ---- helpers
    def _same_wine_words(self, a: frozenset, b: frozenset, row_a: int, row_b: int) -> bool:
        """True if two word sets differ only in common words or producer-name words."""
        producers = set(self._winery[row_a].split()) | set(self._winery[row_b].split())
        return (a ^ b) <= (self._common_words | producers)

    def _agreement(self, row: int, label: dict) -> float:
        """Small bonus/penalty from details that agree or conflict."""
        m = self.fp.meta
        adjust = 0.0
        color = _norm_text(label.get("color"))
        if color and m["color_key"].iat[row]:
            adjust += 3 if color == m["color_key"].iat[row] else -25
        style = _norm_text(label.get("style"))
        if style and _norm_text(m["style_group"].iat[row]) not in ("", style):
            adjust -= 25
        region = _norm_text(label.get("region"))
        if region and region in self.fp._related_regions(m["region_key"].iat[row] or "~"):
            adjust += 3
        return adjust

    def _decide(self, scored: list, accept: float, note_unmatched: str) -> Identification:
        """Best distinct wines first; accept the top one if it clearly wins."""
        best_by_wine: dict = {}
        for score, row in scored:
            key = self.fp._key[row]
            if key not in best_by_wine or score > best_by_wine[key][0]:
                best_by_wine[key] = (score, row)
        ranked = sorted(best_by_wine.values(), reverse=True)
        candidates = [dict(self.summary(row), match_score=round(s, 1)) for s, row in ranked[:3]]
        if not ranked:
            return Identification(False, note=note_unmatched)
        top, row = ranked[0]
        runner_up = ranked[1][0] if len(ranked) > 1 else 0
        if top >= accept and top - runner_up >= MARGIN:
            return Identification(True, wine_id=int(self.fp.meta["wine_id"].iat[row]),
                                  wine=self.summary(row), candidates=candidates)
        return Identification(False, candidates=candidates, note=note_unmatched)


def _num(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else round(float(value), 2)
