"""Price classification, validation and presentation (pure functions, no database).

Two kinds of price are never mixed:

  historical  what a review, critic list or catalog printed, date unknown.
              Says what a wine cost once, never what it costs now.
  retail      one retailer's price on one date. It counts as a CURRENT price only
              while it is verified: retailer, date, currency, bottle size and source
              link all recorded, at most MAX_AGE_DAYS old, and no open problem flag.

Bottle size is never filled in. Where a source gave none, estimates ASSUME 750 ml and
say so (hist_size_basis), except where that is doubtful: the title states another size,
or the wine is a dessert wine (often half bottles). Those prices are shown with their
size, and never used for price filters.

Validation only adds flags. It never changes or removes a price, and being expensive
is never a problem by itself (peer_outlier is information only).
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Optional

import numpy as np
import pandas as pd

HISTORICAL_TYPES = ("review", "critic_average", "catalog", "unknown")
PRICE_TYPES = (*HISTORICAL_TYPES, "retail")
STANDARD_ML = 750
MAX_AGE_DAYS = 60
SPREAD_LIMIT = 2.0  # highest / lowest price of one wine that counts as a conflict
YEAR_CONFLICT = 4.0  # a year-like price this far from the wine's others is a typo
PEER_Z, PEER_MIN = 5.0, 30

# error: not usable. review: a person should look; not trusted until then. info: no effect.
SEVERITY = {
    "non_positive": "error",
    "invalid_currency": "error",
    "invalid_bottle_size": "error",
    "invalid_date": "error",
    "year_as_price": "error",
    "price_equals_vintage": "review",
    "price_conflict": "review",
    "incomplete_retail": "review",
    "observed_before_vintage": "review",
    "peer_outlier": "info",
    "duplicate": "info",
    "non_standard_bottle": "info",
    "size_stated_in_title": "info",
}
CONFLICT_RULES = ("price_conflict", "price_equals_vintage", "observed_before_vintage")

ROW_COLS = ["price_id", "wine_id", "vintage", "price", "currency", "bottle_ml", "price_type",
            "retailer", "source_name", "source_url", "observed_at", "country", "varietal", "color",
            "style", "title"]
# Per-wine price columns carried into the flavor-profile metadata.
PRICE_COLS = ["hist_price_usd", "hist_low_usd", "hist_high_usd", "hist_n", "hist_vintage_from",
              "hist_vintage_to", "hist_status", "hist_size_basis", "hist_bottle_ml", "retail_price", "retail_currency", "retail_name",
              "retail_observed_at", "retail_bottle_ml", "retail_url", "retail_vintage"]


def missing(v) -> bool:
    return v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and np.isnan(v)) or v == ""


def parse_date(value) -> Optional[dt.date]:
    """The calendar date of an ISO 8601 date or date-time; None if it isn't one."""
    if missing(value) or not re.match(r"\d{4}-\d{2}-\d{2}(?:[T ]|$)", str(value)):
        return None
    try:
        return dt.date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def valid_currency(value) -> bool:
    return isinstance(value, str) and bool(re.fullmatch(r"[A-Z]{3}", value))


_ML = re.compile(r"(?<![\w.])(\d{2,4})\s?-?\s?ml\b", re.I)
_LITRES = re.compile(r"(?<![\w.,])(\d(?:[.,]\d{1,2})?)\s?-?\s?(?:l|liters?|litres?)\b", re.I)


def stated_ml(title) -> Optional[int]:
    """The bottle size a title states ('Eiswein 375ml', '3 L Zinfandel'), else None."""
    if missing(title):
        return None
    if m := _ML.search(title):
        ml = int(m[1])
    elif m := _LITRES.search(title):
        ml = round(float(m[1].replace(",", ".")) * 1000)
    else:
        return None
    return ml if 20 <= ml <= 30000 else None


def size_basis(rows: pd.DataFrame) -> pd.DataFrame:
    """Columns size (ml or NaN) and basis for each row, keeping known and assumed apart:
    recorded (the source gave it), title (the title states it), unknown (dessert wine,
    no size), assumed (no size; 750 ml assumed, size stays NaN)."""
    stated = rows.title.map(stated_ml).astype(float)
    size = rows.bottle_ml.astype(float)
    basis = np.select([size.notna(), stated.notna(), rows["style"] == "Dessert"], ["recorded", "title", "unknown"], "assumed")
    return pd.DataFrame({"size": size.fillna(stated), "basis": basis}, index=rows.index)


def validate(rows: pd.DataFrame, today: Optional[dt.date] = None) -> pd.DataFrame:
    """Flags for every suspicious row: price_id, rule, severity, detail."""
    today = today or dt.date.today()
    rows = rows.reset_index(drop=True)
    flags: list[tuple] = []

    def flag(pid, rule, detail):
        flags.append((int(pid), rule, SEVERITY[rule], detail))

    # --- each row on its own
    bad = set()
    cols = ["price_id", "price", "currency", "bottle_ml", "price_type", "retailer", "source_url", "observed_at", "vintage"]
    for r in rows[cols].itertuples(index=False):
        n = len(flags)
        if missing(r.price) or not np.isfinite(r.price) or r.price <= 0:
            flag(r.price_id, "non_positive", f"price {r.price}")
        if not valid_currency(r.currency):
            flag(r.price_id, "invalid_currency", f"currency {r.currency!r}")
        if not missing(r.bottle_ml):
            if not 20 <= r.bottle_ml <= 30000:
                flag(r.price_id, "invalid_bottle_size", f"{r.bottle_ml:g} ml")
        seen = parse_date(r.observed_at)
        if not missing(r.observed_at) and (seen is None or seen > today):
            flag(r.price_id, "invalid_date", f"observed_at {r.observed_at}")
        if len(flags) > n:
            bad.add(r.price_id)
        if not missing(r.bottle_ml) and r.bottle_ml != STANDARD_ML:
            flag(r.price_id, "non_standard_bottle", f"{r.bottle_ml:g} ml")
        if seen and not missing(r.vintage) and seen.year < r.vintage:
            flag(r.price_id, "observed_before_vintage", f"observed {seen}, vintage {int(r.vintage)}")
        if r.price_type == "retail":
            gaps = [c for c in ("retailer", "observed_at", "bottle_ml", "source_url") if missing(getattr(r, c))]
            if gaps:
                flag(r.price_id, "incomplete_retail", "missing " + ", ".join(gaps))

    ok = rows[~rows.price_id.isin(bad)].copy()
    sizes = size_basis(ok)
    ok["sized"], ok["basis"] = sizes["size"].notna(), sizes.basis
    ok["unit"] = ok.price * STANDARD_ML / sizes["size"].fillna(STANDARD_ML)
    for r, ml in zip(ok.itertuples(), sizes["size"]):
        if r.basis == "title" and ml != STANDARD_ML:
            flag(r.price_id, "size_stated_in_title", f"title states {ml:g} ml; size not recorded")

    # --- a vintage year typed into the price
    hist = ok[ok.price_type != "retail"]
    by_wine = dict(tuple(hist[hist.duplicated(["wine_id", "currency"], keep=False)].groupby(["wine_id", "currency"])))
    years = hist[(hist.price == hist.vintage)]
    typo = set()
    for r in years.itertuples():
        group = by_wine.get((r.wine_id, r.currency))
        others = group[group.price_id != r.price_id].unit if group is not None else []
        if len(others) and _ratio(r.unit, np.median(others)) >= YEAR_CONFLICT:
            flag(r.price_id, "year_as_price", f"price {r.price:g} equals the vintage; other prices ~{np.median(others):g}")
            typo.add(r.price_id)
        else:
            flag(r.price_id, "price_equals_vintage", f"price {r.price:g} equals the vintage")

    # --- prices of one wine that disagree
    for group in by_wine.values():
        group = group[~group.price_id.isin(typo)]
        if not group.sized.all():  # an unknown size can only be compared with 750 ml and other unknowns
            group = group[~group.sized | (group.unit == group.price)]
        unit = group.unit.to_numpy()
        if len(unit) < 2 or unit.max() / unit.min() < SPREAD_LIMIT:
            continue
        off = []
        if len(unit) > 2:
            rest = np.array([np.median(np.delete(unit, i)) for i in range(len(unit))])
            off = np.flatnonzero(np.maximum(unit / rest, rest / unit) >= SPREAD_LIMIT)
        if not len(off):  # no single outlier: the extremes disagree
            off = np.unique([unit.argmin(), unit.argmax()] if len(unit) > 2 else [0, 1])
        for i in off:
            flag(group.price_id.iloc[i], "price_conflict",
                 f"wine's prices range {unit.min():g}-{unit.max():g} {group.currency.iloc[0]}")

    # --- unusual for its peers: information only, so legitimate luxury wines keep their price
    peer = hist.copy()
    peer["kind"] = peer.varietal.fillna(peer.color).fillna("?")
    peer["log"] = np.log(peer.unit)
    keys = ["currency", "country", "kind"]
    g = peer.groupby(keys, dropna=False).log
    peer["n"], med = g.transform("size"), g.transform("median")
    mad = (peer.log - med).abs().groupby([peer[k] for k in keys], dropna=False).transform("median")
    z = (peer.log - med) / (1.4826 * mad.where(mad > 0))
    for r, score in zip(peer.itertuples(), z):
        if r.n >= PEER_MIN and abs(score) > PEER_Z:
            flag(r.price_id, "peer_outlier", f"{r.unit:g} {r.currency} is unusual for {r.kind}, {r.country}")

    same = ["wine_id", "vintage", "price", "currency", "bottle_ml", "price_type", "retailer", "source_url", "observed_at"]
    for pid in rows[rows.duplicated(same, keep="first")].price_id:
        flag(pid, "duplicate", "same price recorded more than once")
    return pd.DataFrame(flags, columns=["price_id", "rule", "severity", "detail"])


def _ratio(a, b):
    return max(a / b, b / a) if a > 0 and b > 0 else np.inf


def apply_decisions(flags: pd.DataFrame, decisions: dict) -> pd.DataFrame:
    """Overlay people's decisions {(price_id, rule): status}: 'dismissed' flags have no
    effect; 'confirmed' ones make the price unusable."""
    if not decisions or flags.empty:
        return flags
    status = [decisions.get(k) for k in zip(flags.price_id, flags.rule)]
    out = flags.assign(severity=["error" if s == "confirmed" else v for s, v in zip(status, flags.severity)])
    return out[[s != "dismissed" for s in status]]


def summarize(rows: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """One row of PRICE_COLS per wine, indexed by wine_id.

    hist_status: 'reliable'     prices agree; may be used for price filters
                 'conflicting'  prices disagree; shown as a range, never used to filter
                 'other_size'   only for bottles that aren't 750 ml; shown, never used to filter
                 'size_unknown' dessert wine with no recorded size; shown, never used to filter
                 'suspect'      only unusable prices; not shown
    hist_size_basis: recorded / title / assumed / mixed / unknown. hist_bottle_ml is set
    only when a size is actually known, never when it is assumed.
    """
    errors = set(flags.price_id[flags.severity == "error"])
    doubtful = set(flags.price_id[flags.rule.isin(CONFLICT_RULES)])
    reviews = set(flags.price_id[flags.severity == "review"])
    usd = rows[(rows.price_type != "retail") & (rows.currency == "USD")]
    usd = usd.join(size_basis(usd))
    good = usd[~usd.price_id.isin(errors)]
    # One kind of bottle per estimate: 750 ml (known or assumed), else unknown, else the
    # wine's most common other size. Sizes are never mixed or converted.
    standard = (good["size"] == STANDARD_ML) | (good.basis == "assumed")
    good = good.assign(kind=np.select([standard, good.basis == "unknown"], [0.0, 1.0], good["size"]))
    order = good.groupby(["wine_id", "kind"]).size().rename("n").reset_index()
    order["rank"] = order.kind.clip(upper=2)
    order = order.sort_values(["wine_id", "rank", "n", "kind"], ascending=[True, True, False, True])
    good = good.merge(order.drop_duplicates("wine_id")[["wine_id", "kind"]], on=["wine_id", "kind"])
    g = good.groupby("wine_id")
    out = pd.DataFrame({
        "hist_price_usd": g.price.median().round(2), "hist_low_usd": g.price.min(), "hist_high_usd": g.price.max(),
        "hist_n": g.size(), "hist_vintage_from": g.vintage.min(), "hist_vintage_to": g.vintage.max(),
    })
    out["hist_status"] = "reliable"
    bases = g.basis.agg(lambda s: s.iloc[0] if s.nunique() == 1 else "mixed")
    out["hist_size_basis"] = bases
    out["hist_bottle_ml"] = g["size"].first().where(~bases.isin(["assumed", "mixed", "unknown"]))
    kind = g.kind.first()
    out.loc[kind == 1, "hist_status"] = "size_unknown"
    out.loc[kind > 1, "hist_status"] = "other_size"
    out.loc[out.index.isin(good.wine_id[good.price_id.isin(doubtful)]), "hist_status"] = "conflicting"
    only_bad = usd.wine_id[~usd.wine_id.isin(out.index)].unique()
    out = out.reindex(out.index.append(pd.Index(only_bad, dtype=out.index.dtype)))
    out.loc[only_bad, "hist_status"] = "suspect"

    shop = rows[(rows.price_type == "retail") & ~rows.price_id.isin(errors | reviews)]
    shop = shop[(shop.currency == "USD") & (shop.bottle_ml == STANDARD_ML)].copy()
    shop["day"] = shop.observed_at.map(parse_date)
    shop = shop[shop.day.notna()].sort_values(["day", "price_id"]).drop_duplicates("wine_id", keep="last").set_index("wine_id")
    shop = shop[["price", "currency", "retailer", "observed_at", "bottle_ml", "source_url", "vintage"]]
    shop.columns = [c for c in PRICE_COLS if c.startswith("retail")]
    out.index.name = "wine_id"
    return out.join(shop, how="outer").reindex(columns=PRICE_COLS)


# ---- presentation -----------------------------------------------------------------
def current_price(m, today: Optional[dt.date] = None) -> Optional[dict]:
    """The verified current price in a wine's PRICE_COLS, or None. Freshness is checked
    here, when it is shown, because saved profiles can be months old."""
    today = today or dt.date.today()
    seen = parse_date(m["retail_observed_at"])
    if missing(m["retail_price"]) or seen is None or not 0 <= (today - seen).days <= MAX_AGE_DAYS:
        return None
    if any(missing(m[c]) for c in ("retail_currency", "retail_name", "retail_bottle_ml", "retail_url")):
        return None
    return {"amount": float(m["retail_price"]), "currency": m["retail_currency"], "retailer": m["retail_name"],
            "observed_at": seen.isoformat(), "bottle_ml": int(m["retail_bottle_ml"]), "source_url": m["retail_url"],
            "vintage": None if missing(m["retail_vintage"]) else int(m["retail_vintage"])}


def historical_price(m) -> Optional[dict]:
    if missing(m["hist_price_usd"]):
        return None
    year = lambda v: None if missing(v) else int(v)
    return {"typical_usd": float(m["hist_price_usd"]), "low_usd": float(m["hist_low_usd"]),
            "high_usd": float(m["hist_high_usd"]), "records": int(m["hist_n"]),
            "vintage_from": year(m["hist_vintage_from"]), "vintage_to": year(m["hist_vintage_to"]),
            "reliable": m["hist_status"] == "reliable", "status": None if missing(m["hist_status"]) else m["hist_status"], "observed_at": None,
            "bottle_ml": year(m["hist_bottle_ml"]), "bottle_size_basis": None if missing(m["hist_size_basis"]) else m["hist_size_basis"]}


def _usd(v: float) -> str:
    return f"${v:,.0f}" if v == round(v) or v >= 100 else f"${v:,.2f}"


def price_info(m, today: Optional[dt.date] = None) -> dict:
    """What the app may say about a wine's price. ``text`` is safe to show as it is."""
    now, old = current_price(m, today), historical_price(m)
    if now:
        text = (f"Current price {_usd(now['amount'])} at {now['retailer']}, "
                f"seen {now['observed_at']} ({now['bottle_ml']} ml, "
                f"{'vintage not recorded' if now['vintage'] is None else str(now['vintage']) + ' vintage'})")
    elif old:
        a, b = old["vintage_from"], old["vintage_to"]
        when = "vintage unknown" if a is None else f"{a} vintage" if a == b else f"{a}-{b} vintages"
        ml, basis = old["bottle_ml"], old["bottle_size_basis"]
        size = {"recorded": f"{ml} ml", "title": f"{ml} ml per its title", "unknown": "bottle size unknown",
                "mixed": "750 ml, partly assumed"}.get(basis, "750 ml assumed")
        if old["status"] == "conflicting":
            text = f"Past prices conflict, {_usd(old['low_usd'])}-{_usd(old['high_usd'])} ({when}; {size}; not current)"
        else:
            text = f"Past price about {_usd(old['typical_usd'])} ({when}; {size}; not current)"
    elif m["hist_status"] == "suspect":
        text = "No reliable price on record"
    else:
        text = "No price on record"
    return {"text": text, "is_current": bool(now), "current": now, "historical": old}


def filter_prices(meta: pd.DataFrame, today: Optional[dt.date] = None) -> np.ndarray:
    """USD price per wine for price FILTERS only: verified current, else reliable
    historical, else NaN (excluded by any price filter). Never used for similarity."""
    prices = meta["hist_price_usd"].where(meta["hist_status"] == "reliable").to_numpy(np.float64).copy()
    for i in np.flatnonzero(meta["retail_price"].notna().to_numpy()):
        now = current_price(meta.iloc[i], today)
        if now and now["currency"] == "USD":
            prices[i] = now["amount"]
    return prices
