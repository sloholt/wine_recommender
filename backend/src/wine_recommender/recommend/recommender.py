"""The recommender service the app calls: identify a bottle, then find similar ones.

    rec = WineRecommender()                      # loads profiles once (~4 s)
    found = rec.identify_photo("label.jpg")      # OCR + Claude -> label -> catalog match
    found = rec.identify_text("Whispering Angel")
    picks = rec.recommend(wine_id=found["wine_id"], max_price=25)
    picks = rec.recommend(label=found["label"])  # bottle not in the catalog

Every method returns plain JSON-ready dicts, so the same functions serve as the
Claude agent's tools and as the no-LLM demo mode.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Optional

from wine_recommender.recommend.flavor_profiles import PROFILE_DIR, STILL, FlavorProfiles
from wine_recommender.catalog.identify import WineIdentifier, _num
from wine_recommender.pricing.rules import price_info
from wine_recommender.recommend.grapes import variety_text

COLORS = {"red": "Red", "white": "White", "rose": "Rosé", "rosé": "Rosé", "orange": "Orange"}
STYLES = {"still": "Still", "sparkling": "Sparkling", "dessert": "Dessert", "fortified": "Fortified"}
MAX_K = 10
UPLOAD_DIR = Path(tempfile.gettempdir()) / "wine_recommender_uploads"


class WineRecommender:
    def __init__(self, profiles_dir: Path = PROFILE_DIR):
        self.fp = FlavorProfiles.load(profiles_dir)
        self.identifier = WineIdentifier(self.fp)

    # ---- identify
    def identify_photo(self, image_path: str, use_claude: bool = True) -> dict:
        """Label photo -> identification, Cloud Vision first, Claude only if needed.

        1. Cloud Vision reads the label text. If that text alone identifies a
           catalog wine with confidence, done: no Claude call.
        2. Otherwise (no OCR credentials, unreadable text, or no confident match)
           Claude reads the photo itself, with the OCR text as a spelling
           cross-check, filling in what OCR missed (curved seals, sideways small
           print, stylized names) -> structured label -> catalog match. A label
           that matches nothing is still returned as a reference for
           recommending from its grape, region and color.
        Without Claude (demo mode) only step 1 runs.
        ``identified_by`` in the result says which step decided.
        """
        from wine_recommender.labels.extract_label import run_ocr

        clean = self._clean_photo(image_path)
        ocr_text = run_ocr(clean)  # "" if Vision is unavailable or finds nothing
        ocr = None
        if ocr_text.strip():
            ocr = self.identifier.from_ocr_text(ocr_text)
            if ocr.matched:
                return dict(ocr.to_dict(), identified_by="label text (Cloud Vision)",
                            ocr_text=ocr_text[:300])

        if not use_claude:
            if ocr is None:
                return {"matched": False, "identified_by": None, "note": "Could not read the "
                        "label (OCR unavailable or no text found). Type the wine name instead."}
            return dict(ocr.to_dict(), identified_by=None, ocr_text=ocr_text[:300])

        from wine_recommender.labels.extract_label import extract_label_from_photo, to_label_record

        extraction = extract_label_from_photo(clean, ocr_text=ocr_text)
        label = to_label_record(extraction)
        result = self.identifier.from_label(label).to_dict()
        why = "no OCR text" if ocr is None else "OCR text didn't identify the wine"
        # The label itself is a usable reference when the bottle isn't in the catalog.
        return dict(result, label=label, label_warnings=extraction.get("warnings", []),
                    identified_by=f"Claude read the photo ({why})")

    def identify_text(self, text: str) -> dict:
        return self.identifier.from_text(text).to_dict()

    # ---- recommend
    def recommend(
        self,
        wine_id: Optional[int] = None,
        label: Optional[dict] = None,
        k: int = 5,
        max_price: Optional[float] = None,
        min_price: Optional[float] = None,
        color: Optional[str] = None,
        style: Optional[str] = None,
        country: Optional[str] = None,
    ) -> dict:
        """Similar wines to a catalog wine (``wine_id``) or to an unmatched ``label``.

        color / style / country / price are the user's filters ("a white instead",
        "something sparkling", "under $20"); without them the query wine's own color
        is kept and other styles rank below same-style matches.
        """
        k = max(1, min(int(k or 5), MAX_K))
        color = _pick(COLORS, color, "color")
        style = _pick(STYLES, style, "style")
        filters = dict(max_price=max_price, min_price=min_price, country=country or None)

        if wine_id is not None:
            wine_id = int(wine_id)
            row = self.fp.row(wine_id)  # KeyError for an unknown id -> tool error
            reference = self.identifier.summary(row)
            recs = self.fp.similar(
                wine_id, k=k, color=color, style=style, same_style_only=bool(style), **filters
            )
        elif label:
            label_color = _pick(COLORS, label.get("color"), "color", strict=False)
            label_style = _pick(STYLES, label.get("style"), "style", strict=False) or STILL
            vector, level = self.fp.profile_for(
                color=label_color, variety=label.get("variety"),
                country=label.get("country"), region=label.get("region"), style=label_style,
            )
            reference = {
                "wine": " ".join(str(label.get(f)) for f in ("producer", "wine_name") if label.get(f)),
                "note": f"Not in the catalog; using a typical {level.replace('+', ' and ')} profile.",
                **{f: label.get(f) for f in ("variety", "region", "country", "vintage")},
                "color": label_color, "style": label_style,
            }
            recs = self.fp.similar(
                vector=vector, k=k, color=color or label_color, style=style or label_style,
                same_style_only=bool(style), region=label.get("region"),
                grapes=label.get("variety"), **filters,
            )
        else:
            return {"error": "No reference wine: identify the wine first, or pass a candidate's wine_id."}

        if recs.empty:
            return {"reference": reference, "recommendations": [],
                    "note": "No wines match these filters. Loosen price, color, style or country."
                    + (" The price limit was applied to historical price estimates where there was no current price, "
                       "and leaves out wines without a reliable one."
                       if max_price is not None or min_price is not None else "")}
        picks = [self._pick_row(r) for r in recs.itertuples()]
        result = {"reference": reference, "recommendations": picks}
        if max_price is not None or min_price is not None:
            result["price_filter"] = dict(price_filter_basis(picks), max_usd=max_price, min_usd=min_price)
            result["price_note"] = result["price_filter"]["note"]
        return result

    # ---- helpers
    def _pick_row(self, r) -> dict:
        info = price_info(r._asdict())
        return {
            "wine": r.title,
            "winery": r.winery,
            "variety": variety_text(r.variety, self.fp.meta["grapes"].iat[self.fp.row(r.wine_id)]),
            "style": r.style_group,
            "region": r.region,
            "country": r.country,
            "price": info,
            "critic_score": _num(r.critic_score),
            "user_rating": _num(r.user_score),
            # Overall score (recommend/scoring.py) as a whole percent: comparable within one list only.
            "similarity_pct": round(100 * max(0.0, float(r.similarity))),
            "why": r.match,
            "shared_flavors": [f for f in (r.shared_flavors or "").split(", ") if f],
        }

    @staticmethod
    def _clean_photo(image_path: str) -> Path:
        """Upright, shrink and re-save the photo under a unique name (no overwrites)."""
        from wine_recommender.labels.image_preprocessing import preprocess_image

        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        return preprocess_image(image_path, UPLOAD_DIR / f"label_{uuid.uuid4().hex[:10]}.jpg")


def price_filter_basis(picks: list) -> dict:
    """What a price limit was actually compared with, for these picks."""
    current = sum(p["price"]["is_current"] for p in picks)
    if current == len(picks):
        return {"basis": "current", "note": "Price limit applied to current prices, each with its shop and date."}
    which = "historical price estimates" if not current else (
        f"historical price estimates for {len(picks) - current} of these {len(picks)} wines, and current prices for {current}")
    return {"basis": "mixed" if current else "historical_estimate",
            "note": f"Price limit applied to {which}. Historical estimates come from old reviews and lists "
                    "(750 ml assumed where no size was recorded) and are not a current budget limit: "
                    "today's price may be higher or lower."}


def _pick(choices: dict, value, what: str, strict: bool = True) -> Optional[str]:
    """'Rosé' / 'rose' -> 'Rosé'. Unknown values raise (tool error) unless strict=False."""
    if value is None or str(value).strip() == "":
        return None
    key = str(value).strip().lower()
    if key in choices:
        return choices[key]
    if strict:
        raise ValueError(f"{what} must be one of {sorted(set(choices.values()))}")
    return None
