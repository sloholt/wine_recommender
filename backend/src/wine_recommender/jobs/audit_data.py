"""Read-only data quality and coverage audit of the wine database.

    python -m wine_recommender.jobs.audit_data
    python -m wine_recommender.jobs.audit_data --no-retrieval   # database checks only

Writes artifacts/audit/: report.md, summary.json, and CSVs of the rows behind the
main problems. Each run is also kept in history/, and the report shows what changed
since the previous run, so it can be re-run as the database grows. Never writes to
the database (opened mode=ro + query_only) and never changes the saved profiles.

Checks against the raw source files (agreement between sources, wrong merges) run
only when those files are in data/raw/. Benchmark wines: data/reference/audit_benchmarks.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from wine_recommender.config import ARTIFACT_DIR, DATA_DIR
from wine_recommender.ingestion.core.normalize import fold
from wine_recommender.ingestion.core.tasting import parse_tasting_note

BENCHMARKS = DATA_DIR / "reference" / "audit_benchmarks.json"
TYPE_WORDS = set(
    "chateau domaine domaines estate estates winery wines wine vineyard vineyards cellars "
    "cellar bodega bodegas cantina tenuta maison weingut quinta vina casa cave caves the de la "
    "le les du des d l di del della dei y et and e of by s".split())
COLOR_WORDS = set("rose rosado rosato red rouge rosso tinto white blanc bianco blanco branco".split())
VALID_COLORS = {"Red", "White", "Rosé", "Orange"}
PRICE_BANDS = [0, 10, 15, 20, 30, 50, 100, 10**9]
GRAPE_SYNONYMS = [("Rolle", "Vermentino"), ("Trebbiano", "Ugni blanc"), ("Zinfandel", "Primitivo"),
                  ("Tempranillo", "Tinta Roriz"), ("Grenache", "Garnacha"), ("Syrah", "Shiraz"),
                  ("Mourvèdre", "Monastrell"), ("Pinot Gris", "Pinot Grigio"),
                  ("Malbec", "Côt"), ("Carignan", "Cariñena")]
WINEMAKING = {"oak / barrel": r"\boak|\bbarrel|\bbarrique", "stainless steel": r"stainless|\bsteel",
              "malolactic": r"malolactic", "lees": r"\blees\b", "organic / biodynamic": r"organic|biodynamic",
              "whole cluster": r"whole[- ]cluster", "skin contact / maceration": r"skin[- ]contact|macerat",
              "ferment*": r"\bferment"}


class Audit:
    def __init__(self, db: Path, out: Path):
        self.conn = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        self.conn.execute("PRAGMA query_only = ON")
        self.out, self.lines, self.stats = out, [], {}

    def df(self, sql, *params):
        return pd.read_sql_query(sql, self.conn, params=params)

    def one(self, sql, *params):
        return self.conn.execute(sql, params).fetchone()[0] or 0

    def h(self, title):
        print(title, flush=True)
        self.lines += ["", f"## {title}", ""]

    def p(self, text):
        self.lines += [text, ""]

    def stat(self, key, value):
        self.stats[key] = round(float(value), 4) if isinstance(value, (float, np.floating)) else int(value)
        return self.stats[key]

    def table(self, rows, columns):
        self.lines.append("| " + " | ".join(columns) + " |")
        self.lines.append("|" + "---|" * len(columns))
        for row in rows:
            self.lines.append("| " + " | ".join(_cell(v) for v in row) + " |")
        self.lines.append("")

    def counts(self, series, name, top=15):
        vc = series.fillna("(missing)").value_counts()
        self.table([(k, v, f"{v / len(series):.1%}") for k, v in vc.head(top).items()], [name, "wines", "share"])

    def save(self, name, frame):
        frame.to_csv(self.out / name, index=False, encoding="utf-8-sig")


def _cell(v):
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:,.2f}"
    return "" if v is None else str(v).replace("|", "/").replace("\n", " ")


def _tokens(text):
    return [t for t in fold(text or "").split() if not t.isdigit()]


def load_wines(a: Audit) -> pd.DataFrame:
    """One row per wine with the attributes the audit needs."""
    w = a.df("""
        SELECT w.*, wy.name winery, r.name region, c.name country,
          (SELECT COUNT(*) FROM wine_grapes g WHERE g.wine_id=w.wine_id) n_grapes,
          (SELECT COUNT(blend_percentage) FROM wine_grapes g WHERE g.wine_id=w.wine_id) n_pct,
          (SELECT COUNT(*) FROM wine_aromas x WHERE x.wine_id=w.wine_id) n_aromas,
          (SELECT COUNT(*) FROM wine_pairings x WHERE x.wine_id=w.wine_id) n_pairings,
          s.body, s.acidity, s.tannin, s.sweetness, s.finish
        FROM wines w LEFT JOIN wineries wy USING(winery_id)
        LEFT JOIN regions r ON r.region_id=w.region_id
        LEFT JOIN countries c ON c.country_id=r.country_id
        LEFT JOIN wine_sensory s ON s.wine_id=w.wine_id""")
    src = a.df("""SELECT wine_id, COUNT(*) n_sources, GROUP_CONCAT(DISTINCT source_name) sources,
        COUNT(NULLIF(TRIM(COALESCE(tasting_note,'')),'')) n_notes FROM wine_sources GROUP BY 1""")
    prices = a.df("""SELECT wine_id, AVG(price) avg_usd, MIN(price) min_usd, MAX(price) max_usd,
        COUNT(*) n_usd FROM wine_prices WHERE currency='USD' GROUP BY 1""")
    last = a.df("""SELECT s.wine_id, MAX(v.vintage) last_reviewed FROM wine_sources s
        JOIN wine_vintages v USING(vintage_id) WHERE s.tasting_note IS NOT NULL GROUP BY 1""")
    ratings = a.df("""SELECT wine_id, SUM(CASE WHEN scale=5 THEN COALESCE(rating_count,1) ELSE 0 END) n_user,
        SUM(scale=100) n_critic FROM wine_ratings GROUP BY 1""")
    for other in (src, prices, last, ratings):
        w = w.merge(other, on="wine_id", how="left")
    for col in ("n_sources", "n_notes", "n_user", "n_critic"):
        w[col] = w[col].fillna(0).astype(int)
    w["sources"] = w["sources"].fillna("(none)")
    w["eligible"] = w["n_aromas"] >= 2  # the recommender's own-profile rule
    return w


def volume(a, w):
    a.h("1. Size and wine identities")
    a.stat("wines", len(w))
    for t in ("wineries", "regions", "grapes", "wine_vintages", "wine_sources", "wine_aromas",
              "wine_prices", "wine_ratings", "user_ratings"):
        a.stat(f"rows_{t}", a.one(f"SELECT COUNT(*) FROM {t}"))
    w["producer_core"] = [" ".join(t for t in _tokens(x) if t not in TYPE_WORDS) or fold(x or "") for x in w.winery]
    grape_words = {t for (n,) in a.conn.execute("SELECT name FROM grapes") for t in _tokens(n)}
    strict = w.winery.map(lambda x: fold(x or "")) + "|" + w.name.map(fold) + "|" + w.color.fillna("") + "|" + w["style"].fillna("")
    core = []
    for name, prod, region in zip(w.name, w.producer_core, w.region):
        drop = TYPE_WORDS | COLOR_WORDS | set(prod.split()) | set(_tokens(region))
        core.append(" ".join(sorted({t for t in _tokens(name) if t not in drop})))
    w["name_core"] = core
    loose = w.producer_core + "|" + w.country.fillna("") + "|" + w.name_core + "|" + w.color.fillna("") + "|" + w["style"].fillna("")
    named = w.winery.notna() & (w.name_core != "")
    a.stat("identities_strict", strict[w.winery.notna()].nunique() + int(w.winery.isna().sum()))
    a.stat("identities_loose", loose[named].nunique() + int((~named).sum()))
    a.table([(k, v) for k, v in a.stats.items()], ["measure", "count"])
    a.p("`identities_strict`: accent- and case-insensitive producer + name + color + style, any region. "
        "`identities_loose` also ignores Château/Domaine-type words, color words, and producer or region "
        "words inside the name, so it over-merges some genuinely different wines. The truth lies between.")
    multi = w[named].assign(key=loose[named])
    multi = multi[multi.duplicated("key", keep=False)].sort_values("key")
    distinctive = multi[multi.name_core.map(lambda n: bool(set(n.split()) - grape_words))]
    a.stat("possible_duplicate_rows", len(multi) - multi.key.nunique())
    a.stat("likely_duplicate_rows", len(distinctive) - distinctive.key.nunique())
    a.p(f"Possible extra listings under the loose key: **{a.stats['possible_duplicate_rows']:,}**; "
        f"**{a.stats['likely_duplicate_rows']:,}** share a distinctive (non-grape) name. See possible_duplicates.csv.")
    grp = distinctive.groupby("key")
    split = int((grp.eligible.any() & (distinctive.assign(x=~distinctive.eligible & (distinctive.n_user >= 20)).groupby("key").x.any())).sum())
    a.stat("split_identities_notes_vs_ratings", split)
    a.p(f"In **{split:,}** of those groups one listing has the tasting data and another has the user ratings (20+).")
    a.save("possible_duplicates.csv", multi[["key", "wine_id", "winery", "name", "color", "region", "sources"]])
    nested = w.dropna(subset=["winery"]).groupby(["country", "producer_core"]).winery.agg(lambda s: len({fold(x) for x in s}))
    a.stat("producers_with_several_spellings", (nested > 1).sum())
    a.p(f"Producers stored under more than one name (e.g. Miraval / Château Miraval): "
        f"**{a.stats['producers_with_several_spellings']:,}** (candidates; same core name in one country).")
    a.p("Sources per wine:")
    a.counts(w.sources, "sources", 12)


def distributions(a, w):
    a.h("2. Distributions")
    a.counts(w.color, "color"); a.counts(w["style"].fillna("(null = still, or unknown)"), "style")
    a.counts(w.country, "country"); a.counts(w.region, "region (flat; no appellation level)", 20)
    top = a.df("SELECT g.name, COUNT(*) n FROM wine_grapes JOIN grapes g USING(grape_id) GROUP BY 1 ORDER BY 2 DESC")
    a.table([(n, c, f"{c / len(w):.1%}") for n, c in top.head(20).itertuples(index=False)], ["grape", "wines", "share"])
    a.stat("grapes_on_2_wines_or_fewer", (top.n <= 2).sum())
    v = a.df("""SELECT v.vintage, EXISTS(SELECT 1 FROM wine_sources s WHERE s.wine_id=v.wine_id AND
        s.vintage_id=v.vintage_id AND s.tasting_note IS NOT NULL) reviewed FROM wine_vintages v""")
    a.stat("vintage_rows_with_review", v.reviewed.sum())
    a.p(f"Vintage rows: {len(v):,}, of which only **{int(v.reviewed.sum()):,}** ({v.reviewed.mean():.1%}) "
        "carry a tasting note; the rest are mostly X-Wines' lists of years, not data about those years.")
    r = v[v.reviewed == 1].vintage
    bands = pd.cut(r, [0, 1999, 2004, 2009, 2014, 2017, 2020, 2100],
                   labels=["<=1999", "2000-04", "2005-09", "2010-14", "2015-17", "2018-20", "2021+"])
    a.table([(str(k), int(n), f"{n / len(r):.1%}") for k, n in bands.value_counts(sort=False).items()]
            + [("no year", int(r.isna().sum()), f"{r.isna().mean():.1%}")], ["reviewed vintage", "rows", "share"])
    priced = w.avg_usd.dropna()
    cut = pd.cut(priced, PRICE_BANDS, right=False, labels=["<$10", "$10-15", "$15-20", "$20-30", "$30-50", "$50-100", "$100+"])
    a.table([(str(k), int(n), f"{n / len(priced):.1%}") for k, n in cut.value_counts(sort=False).items()],
            ["average USD price", "wines", "share of priced"])


def coverage(a, w):
    a.h("3. Attribute coverage")
    has = {"producer": w.winery.notna(), "region": w.region.notna(), "country": w.country.notna(),
           "color (valid value)": w.color.isin(VALID_COLORS), "color stated by a source": w.color.isin(VALID_COLORS) & (w.color_inferred == 0),
           "grapes": w.n_grapes > 0, "grape percentages": w.n_pct > 0,
           "real blend percentages (2+ grapes)": (w.n_pct > 1),
           "tasting note": w.n_notes > 0, "2+ tasting notes": w.n_notes > 1, "any aroma": w.n_aromas > 0,
           "2+ aromas (can be recommended)": w.eligible, "5+ aromas": w.n_aromas >= 5,
           "body": w.body.notna(), "acidity": w.acidity.notna(), "tannin": w.tannin.notna(),
           "sweetness": w.sweetness.notna(), "finish": w.finish.notna(), "alcohol": w.abv.notna(),
           "food pairing": w.n_pairings > 0, "USD price": w.avg_usd.notna(), "critic score": w.n_critic > 0,
           "user rating": w.n_user > 0, "20+ user ratings": w.n_user >= 20, "closure": w.closure.notna()}
    segs = {"all": w.color.notna() | True, "Red": w.color == "Red", "White": w.color == "White", "Rosé": w.color == "Rosé",
            "recommendable": w.eligible}
    a.table([[k] + [f"{m[s].mean():.1%}" for s in segs.values()] for k, m in has.items()],
            ["attribute", *(f"{k} ({int(s.sum()):,})" for k, s in segs.items())])
    for k, m in has.items():
        a.stat("coverage_" + re.sub(r"\W+", "_", k).strip("_"), float(m.mean()))
    a.p("By single source (wines coming only from that source):")
    rows = []
    for s in ("Wine Enthusiast", "X-Wines", "Wine Information (Kaggle)", "Vivino", "James Suckling"):
        m = w.sources == s
        if m.any():
            rows.append([s, int(m.sum())] + [f"{has[k][m].mean():.0%}" for k in
                        ("2+ aromas (can be recommended)", "body", "acidity", "tannin", "sweetness", "alcohol", "grapes", "USD price", "user rating")])
    a.table(rows, ["source only", "wines", "2+ aromas", "body", "acidity", "tannin", "sweetness", "alcohol", "grapes", "USD", "user rating"])
    a.p("Winemaking has no columns (no oak, fermentation, aging, residual sugar or certification). "
        "Share of tasting notes whose text mentions it:")
    notes = pd.read_sql_query("SELECT wine_id, tasting_note n FROM wine_sources WHERE TRIM(COALESCE(tasting_note,''))<>''", a.conn)
    low = notes.n.str.lower()
    rows = []
    for k, pat in WINEMAKING.items():
        hit = low.str.contains(pat, regex=True)
        rows.append((k, int(hit.sum()), f"{hit.mean():.1%}", f"{notes[hit].wine_id.nunique() / len(w):.1%}"))
    a.table(rows, ["mention", "notes", "of notes", "of all wines"])
    return notes


def formatting(a, w):
    a.h("4. Invalid and inconsistent values")
    regions = a.df("""SELECT r.region_id, r.name, c.name country, r.parent_region_id,
        (SELECT COUNT(*) FROM wines w WHERE w.region_id=r.region_id) wines FROM regions r JOIN countries c USING(country_id)""")
    grapes = {fold(n) for (n,) in a.conn.execute("SELECT name FROM grapes")}
    cjk = r"[ᄀ-ᇿ　-鿿가-힯]"
    regions["issue"] = np.where(regions.name.str.contains(cjk), "non-Latin text",
                       np.where(regions.name.map(fold).isin(grapes), "same name as a grape (check: some are real places)",
                       np.where(regions.wines == 0, "unused", "")))
    issues = regions[regions.issue != ""]
    a.save("region_issues.csv", issues)
    rows = [("color not a color: " + str(k), int(n)) for k, n in w[w.color.notna() & ~w.color.isin(VALID_COLORS)].color.value_counts().items()]
    rows += [(f"region: {k}", f"{len(g):,} regions / {g.wines.sum():,} wines") for k, g in issues.groupby("issue")]
    rows += [("regions with a parent region", int(regions.parent_region_id.notna().sum())),
             ("region types in use", a.one("SELECT COUNT(DISTINCT region_type) FROM regions")),
             ("wineries with non-Latin text", int(pd.Series([n for (n,) in a.conn.execute("SELECT name FROM wineries")]).str.contains(cjk).sum())),
             ("wine names containing a doubled color word (Red Red)", int(w.name.str.contains(r"\b(?:Red Red|White White|Rosé Rosé)\b").sum())),
             ("alcohol below 5%", int((w.abv < 5).sum())), ("alcohol above 20%", int((w.abv > 20).sum())),
             ("style missing or still (indistinguishable)", int(w["style"].isna().sum()))]
    a.table(rows, ["issue", "count"])
    a.stat("regions_with_parent", regions.parent_region_id.notna().sum())
    a.stat("invalid_colors", (w.color.notna() & ~w.color.isin(VALID_COLORS)).sum())
    rows = []
    for x, y in GRAPE_SYNONYMS:
        n = [a.one("SELECT COUNT(*) FROM wine_grapes JOIN grapes g USING(grape_id) WHERE g.name=? COLLATE NOCASE", g) for g in (x, y)]
        both = a.one("""SELECT COUNT(*) FROM wine_grapes p JOIN grapes g USING(grape_id) JOIN wine_grapes q ON q.wine_id=p.wine_id
            JOIN grapes h ON h.grape_id=q.grape_id WHERE g.name=? COLLATE NOCASE AND h.name=? COLLATE NOCASE""", x, y)
        if all(n):
            rows.append((x, n[0], y, n[1], both))
    a.p("Synonyms stored as two different grapes (the recommender treats them as unrelated):")
    a.table(rows, ["grape", "wines", "synonym", "wines", "wines listing both"])
    a.stat("synonym_pairs_unmerged", len(rows))


def prices(a, w):
    a.h("5. Prices: historical or current?")
    p = a.df("""SELECT p.*, v.vintage FROM wine_prices p LEFT JOIN wine_vintages v USING(vintage_id)""")
    a.stat("prices_with_date", p.observed_at.notna().sum())
    a.stat("prices_with_retailer", p.retailer.notna().sum())
    usd = p[p.currency == "USD"]
    js = usd.source_url.notna()
    a.table([("price rows", len(p)), ("with an observation date", int(p.observed_at.notna().sum())),
             ("with a retailer", int(p.retailer.notna().sum())),
             ("USD rows", len(usd)), ("KRW rows (not used by the app)", int((p.currency == "KRW").sum())),
             ("USD rows for vintage 2017 or older", f"{(usd.vintage <= 2017).sum():,} ({(usd.vintage <= 2017).mean():.1%})"),
             ("USD rows for vintage 2018 or newer", f"{(usd.vintage >= 2018).sum():,} ({(usd.vintage >= 2018).mean():.1%})"),
             ("USD rows with no vintage", int(usd.vintage.isna().sum())),
             ("USD rows with a source link (scraped critic lists)", int(js.sum())),
             ("newest vintage among USD rows without a link", int(usd[~js].vintage.max()))], ["measure", "value"])
    a.stat("usd_prices_vintage_2017_or_older", float((usd.vintage <= 2017).mean()))
    many = w[w.n_usd > 1]
    ratio = many.max_usd / many.min_usd
    a.stat("wines_price_spread_2x", (ratio >= 2).sum())
    a.stat("wines_price_spread_4x", (ratio >= 4).sum())
    if "price_type" in p:
        a.table([(t, int(n)) for t, n in p.price_type.value_counts().items()], ["price type (only retail can be current)", "rows"])
        a.stat("retail_prices", (p.price_type == "retail").sum())
    else:
        a.p("Prices are not classified yet: run `python -m wine_recommender.pricing.store migrate`.")
    a.p(f"{len(many):,} wines have 2+ USD prices; highest/lowest is >= 2x for **{int((ratio >= 2).sum()):,}** "
        f"and >= 4x for **{int((ratio >= 4).sum()):,}** (bad prices or wrong merges; see price_spread.csv).")
    a.save("price_spread.csv", many[ratio >= 2].assign(ratio=ratio)[["wine_id", "winery", "name", "n_usd", "min_usd", "max_usd", "avg_usd", "ratio"]].sort_values("ratio", ascending=False))
    el = w[w.eligible]
    recent = el.last_reviewed >= 2018
    a.stat("recommendable_reviewed_2018_plus", recent.sum())
    a.p(f"Of {len(el):,} recommendable wines, **{int(recent.sum()):,}** ({recent.mean():.1%}) have a review of a 2018+ vintage.")


def raw_rows(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def reliability(a, w, notes):
    a.h("6. Reliability of structure attributes and merges")
    ext = defaultdict(dict)
    for s, e, wid in a.conn.execute("SELECT source_name, external_id, wine_id FROM wine_sources WHERE source_name IN ('X-Wines','Wine Information (Kaggle)')"):
        ext[s][e] = wid
    body = {"Very light-bodied": 1, "Light-bodied": 2, "Medium-bodied": 3, "Full-bodied": 4, "Very full-bodied": 5}
    acid = {"Low": 1, "Medium": 2, "High": 3}
    data = {"X-Wines": {}, "Wine Information": {}, "review text": {}}
    xw = raw_rows(DATA_DIR / "raw" / "XWines_Full_100K_wines.csv")
    for r in xw:
        wid = ext["X-Wines"].get(r["WineID"])
        if wid:
            data["X-Wines"].setdefault(wid, {"body": body.get(r["Body"]), "acidity": acid.get(r["Acidity"])})
    last = lambda v: int(v[-1]) if v and v[-1].isdigit() else None
    for r in raw_rows(DATA_DIR / "raw" / "wine_info" / "wine_info.csv"):
        wid = ext["Wine Information (Kaggle)"].get(r["id"])
        if wid:
            ac, sw = last(r["acidity"]), last(r["sweet"])
            data["Wine Information"].setdefault(wid, {
                "body": last(r["body"]), "acidity": None if ac is None else 1 + (ac - 1) / 2,
                "tannin": last(r["tannin"]), "sweetness": None if sw is None else 1 + (sw - 1) * 3 / 4})
    shared = set(data["X-Wines"]) | set(data["Wine Information"])
    collected = defaultdict(lambda: defaultdict(list))
    self_pairs = defaultdict(list)
    multi = set(w[w.n_notes > 1].wine_id)
    for wid, note in notes.itertuples(index=False):
        if wid in shared or wid in multi:
            s = parse_tasting_note(note).sensory
            for k in ("body", "acidity", "tannin", "sweetness"):
                v = getattr(s, k) if s else None
                if v is not None:
                    collected[wid][k].append(v)
    for wid, d in collected.items():
        data["review text"][wid] = {k: float(np.mean(v)) for k, v in d.items()}
        for k, v in d.items():
            if len(v) > 1:
                self_pairs[k].append((v[0], v[1]))
    rows = []
    names = list(data)
    for k in ("body", "acidity", "tannin", "sweetness"):
        for i, s in enumerate(names):
            for t in names[i + 1:]:
                pairs = [(data[s][x][k], data[t][x][k]) for x in data[s].keys() & data[t].keys()
                         if data[s][x].get(k) is not None and data[t][x].get(k) is not None]
                rows.append(_agreement(k, f"{s} vs {t}", pairs))
        rows.append(_agreement(k, "review text: two reviews of one wine", self_pairs[k]))
    rows = [r for r in rows if r]
    for r in rows:
        a.stat("agree_" + re.sub(r"\W+", "_", f"{r[0]}_{r[1]}").lower(), float(r[3]))
    a.p("Agreement between sources on the same wine (r: 1 = same ordering of wines, 0 = unrelated):")
    a.table(rows, ["attribute", "compared", "wines", "correlation r", "mean difference"])
    if not xw:
        a.p("Raw X-Wines file not found: cross-source and wrong-merge checks skipped.")
        return
    ax = Counter(v["acidity"] for v in data["X-Wines"].values())
    a.stat("xwines_acidity_high_share", ax[3] / sum(ax.values()))
    a.p(f"X-Wines rates acidity 'High' for {ax[3] / sum(ax.values()):.0%} of its wines, so it barely separates wines.")

    # Wrong merges: X-Wines records whose own name has distinctive words the wine lacks.
    raw = {r["WineID"]: r for r in xw}
    common = {t for t_ in ("grapes", "regions", "countries") for (n,) in a.conn.execute(f"SELECT name FROM {t_}") for t in _tokens(n)}
    common |= TYPE_WORDS | COLOR_WORDS | {"cuvee", "vigna", "vigneto", "single", "dit", "lieu", "premier", "grand", "cru", "classe"}
    full = {x.wine_id: x for x in w[["wine_id", "name", "winery", "full_title"]].itertuples()}
    shared_ids = a.df("""SELECT s.external_id, s.wine_id FROM wine_sources s WHERE s.source_name='X-Wines' AND EXISTS
        (SELECT 1 FROM wine_sources t WHERE t.wine_id=s.wine_id AND t.source_id<>s.source_id)""")
    bad = []
    for e, wid in shared_ids.itertuples(index=False):
        if e in raw:
            m, r = full[wid], raw[e]
            known = set(_tokens(m.name)) | set(_tokens(m.full_title)) | set(_tokens(m.winery)) | set(_tokens(r["WineryName"]))
            extra = {t for t in _tokens(r["WineName"]) if len(t) > 2} - known - common
            if extra:
                bad.append((wid, m.winery, m.name, r["WineName"], " ".join(sorted(extra))))
    a.stat("xwines_records_merged", len(shared_ids))
    a.stat("suspect_merges", len(bad))
    a.p(f"{len(shared_ids):,} X-Wines records share a wine with another record. **{len(bad):,}** "
        f"({len(bad) / len(shared_ids):.1%}) carry a distinctive word missing from that wine's name, so they may be a "
        "different wine (candidates; see suspect_merges.csv).")
    a.save("suspect_merges.csv", pd.DataFrame(bad, columns=["wine_id", "winery", "wine", "xwines_record", "unmatched_words"]))
    sources = a.df("SELECT wine_id, source_name, COUNT(*) n FROM wine_sources WHERE source_name='X-Wines' GROUP BY 1 HAVING n>1")
    a.stat("wines_with_2_xwines_records", len(sources))
    a.p(f"Wines holding 2+ X-Wines records: {len(sources):,}.")
    g = a.df("SELECT wine_id, GROUP_CONCAT(g.name) g FROM wine_grapes JOIN grapes g USING(grape_id) GROUP BY 1")
    g = dict(zip(g.wine_id, g.g))
    conf = tot = 0
    seen = set(data["X-Wines"])
    for r in xw:
        wid = ext["X-Wines"].get(r["WineID"])
        if wid in seen and "varietal/100" in (r["Elaborate"] or "").lower() and wid in g:
            tot += 1
            conf += len(g[wid].split(",")) > 1
    a.stat("varietal100_with_several_grapes", conf)
    a.p(f"X-Wines calls {tot:,} wines 100% varietal, but {conf:,} of them ({conf / max(tot, 1):.1%}) hold several grapes "
        "after merging: compositions from different sources (or wrong merges) are pooled.")


def _agreement(attr, label, pairs):
    if len(pairs) < 30:
        return None
    x, y = np.array(pairs, float).T
    r = np.corrcoef(x, y)[0, 1] if x.std() and y.std() else float("nan")
    return attr, label, len(pairs), float(r), float(np.abs(x - y).mean())


def sufficiency(a, w):
    a.h("7. Is there enough for content-based recommendations?")
    core = w.color.isin(VALID_COLORS) & w.region.notna() & (w.n_grapes > 0)
    tiers = [("A: color, region, grapes + 5+ aromas", core & (w.n_aromas >= 5)),
             ("B: color, region, grapes + 2-4 aromas", core & w.n_aromas.between(2, 4)),
             ("C: color, region, grapes, no usable aromas", core & (w.n_aromas < 2)),
             ("D: missing color, region or grapes", ~core)]
    a.table([(k, int(m.sum()), f"{m.mean():.1%}", *(int((m & (w.color == c)).sum()) for c in ("Red", "White", "Rosé"))) for k, m in tiers],
            ["tier", "wines", "share", "Red", "White", "Rosé"])
    for k, m in tiers:
        a.stat("tier_" + k[0], m.sum())
    seg = {"all rosé": w.color == "Rosé"}
    seg["Provence-named rosé"] = seg["all rosé"] & w.region.fillna("").map(lambda r: "provence" in fold(r).split())
    for k, m in seg.items():
        s = w[m]
        a.p(f"{k}: {len(s):,} wines, {int(s.eligible.sum()):,} recommendable ({s.eligible.mean():.1%}), "
            f"{int(s.avg_usd.notna().sum()):,} priced, {int((s.n_user >= 20).sum()):,} with 20+ user ratings, "
            f"{int((s.eligible & (s.last_reviewed >= 2018)).sum()):,} recommendable with a 2018+ review.")
        a.stat("eligible_share_" + fold(k).replace(" ", "_"), float(s.eligible.mean()))
    pop = w.sort_values("n_user", ascending=False).head(1000)
    a.stat("top1000_rated_recommendable", pop.eligible.sum())
    a.p(f"Of the 1,000 wines with the most user ratings, only **{int(pop.eligible.sum())}** can be recommended.")


def split_half(a, w, notes):
    """Can one review of a wine find another review of the SAME wine?"""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    from wine_recommender.ingestion.core.tasting import _aromas, _prep
    from wine_recommender.recommend.review_text import TFIDF_PARAMS, hide_words, words_to_hide

    two = notes.drop_duplicates().groupby("wine_id").n.agg(list)
    two = two[two.map(len) > 1]
    meta = w.set_index("wine_id").loc[two.index]
    gr = dict(a.conn.execute("SELECT wine_id, GROUP_CONCAT(name,'|') FROM wine_grapes JOIN grapes USING(grape_id) GROUP BY 1"))
    info = pd.DataFrame({"variety": meta.varietal, "grapes": [gr.get(i) for i in meta.index], "region": meta.region, "country": meta.country})
    terms = [n for (n,) in a.conn.execute("SELECT DISTINCT aroma_name FROM wine_aromas")]
    hidden = words_to_hide(info, terms) | {t for p in meta.winery.dropna() for t in _tokens(p) if len(t) > 3} - set(" ".join(terms).split())
    rows, rng = [], np.random.default_rng(42)
    for color in ("Red", "White", "Rosé"):
        ids = two.index[(meta.color == color).to_numpy()]
        if len(ids) < 100:  # too few for the test to mean anything
            continue
        n1, n2 = [two[i][0] for i in ids], [two[i][1] for i in ids]
        s1, s2 = [[x.name for x in _aromas(_prep(t))] for t in n1], [[x.name for x in _aromas(_prep(t))] for t in n2]
        vec = TfidfVectorizer(analyzer=lambda x: x).fit(s1 + s2)
        txt = TfidfVectorizer(**TFIDF_PARAMS).fit(hide_words(n1 + n2, hidden))
        sample = rng.choice(len(ids), min(1500, len(ids)), replace=False)
        jac = np.mean([len(set(x) & set(y)) / len(set(x) | set(y)) for x, y in zip(s1, s2) if x or y])
        spaces = {"aromas": (vec.transform(s1), vec.transform(s2)),
                  "review words": (txt.transform(hide_words(n1, hidden)), txt.transform(hide_words(n2, hidden)))}
        sims = {}
        for k, (x, y) in spaces.items():
            sims[k] = (normalize(x)[sample] @ normalize(y).T).toarray()
        sims["both (average)"] = (sims["aromas"] + sims["review words"]) / 2
        for k, m in sims.items():
            own = m[np.arange(len(sample)), sample][:, None]
            rank = (m > own).sum(1) + ((m == own).sum(1) - 1) / 2 + 1
            rows.append((color, k, len(ids), f"{jac:.2f}", f"{(rank <= 10).mean():.1%}", f"{10 / len(ids):.1%}", f"{np.median(rank) / len(ids):.0%}"))
            a.stat(f"split_half_top10_{fold(color)}_{fold(k).replace(' ', '_')}", float((rank <= 10).mean()))
    a.p("Same-wine test: one review of a wine searches all wines' *other* reviews (same color; grape, place and producer names hidden). "
        "Information that identified a wine's taste would put its other review near the top. Reviews of different vintages legitimately differ.")
    a.table(rows, ["color", "compared on", "wines", "aroma overlap of two reviews", "found in top 10", "by chance", "median position (0% best, 50% chance)"])


def retrieval(a, w, bench_path):
    a.h("8. Benchmark: coverage or ranking?")
    from wine_recommender.pricing.rules import price_info
    from wine_recommender.recommend.flavor_profiles import FlavorProfiles

    spec = json.loads(bench_path.read_text(encoding="utf-8"))
    fp = FlavorProfiles.load()
    if len(fp.meta) != len(w):
        a.p(f"WARNING: saved profiles cover {len(fp.meta):,} wines but the database has {len(w):,}; rebuild them.")
    src = dict(zip(fp.meta.wine_id, fp.meta.profile_source))

    def find(b, related=False):
        def ok(x):
            p, n = f" {fold(x.winery or '')} ", set(_tokens(x.name))
            if any(f" {q} " in p for q in b.get("producers_none", [])):
                return False
            if not any(f" {q} " in p for q in b["producers"]) or (b.get("color") and x.color != b["color"]):
                return False
            if related:
                return bool(n & set(b.get("related_any", [])))
            return (set(b.get("name_all", [])) <= n and (not b.get("name_any") or n & set(b["name_any"]))
                    and not n & set(b.get("name_none", [])))
        pool = w[w.winery.fillna("").map(fold).str.contains("|".join(map(re.escape, b["producers"])))]
        hits = [x for x in pool.itertuples() if ok(x)]
        if not related:
            for alt in b.get("also", []):  # the same wine under another producer name
                hits += find({**alt, "color": b.get("color")})
        return hits

    q = max(find(spec["query"]), key=lambda x: x.n_sources)
    a.p(f"Query: **{spec['query']['label']}** = wine {q.wine_id}. Sources: {q.sources} ({q.n_sources} records, {q.n_notes} notes). "
        f"Body {q.body}, acidity {q.acidity}, tannin {q.tannin}, sweetness {q.sweetness}, alcohol {q.abv}. "
        f"Average of {int(q.n_usd or 0)} undated prices ${q.avg_usd:.2f} (${q.min_usd:.0f}-{q.max_usd:.0f}); newest reviewed vintage {q.last_reviewed:.0f}.")
    grapes = [r[0] for r in a.conn.execute("SELECT g.name FROM wine_grapes JOIN grapes g USING(grape_id) WHERE wine_id=?", (q.wine_id,))]
    raw = {r["WineID"]: r["WineName"] for r in raw_rows(DATA_DIR / "raw" / "XWines_Full_100K_wines.csv")}
    xw = [f"{e} = {raw.get(e, '?')}" for (e,) in a.conn.execute("SELECT external_id FROM wine_sources WHERE wine_id=? AND source_name='X-Wines'", (q.wine_id,))]
    a.p(f"Grapes stored: {', '.join(grapes)}. X-Wines records attached: {'; '.join(xw) or 'none'}.")

    def ranking(**kw):
        r = fp.similar(int(q.wine_id), k=len(w), local_share=0, **kw)
        return r, {int(i): n for n, i in enumerate(r.wine_id, 1)}

    pure, r_now = ranking()
    _, r_flavor = ranking(review_weight=0)
    _, r_all = ranking(own_profiles_only=False, review_weight=0)
    kind = pure.match.map(lambda m: "region" if m.startswith("Same region") else "grape" if m.startswith("Shares") else "taste")
    in_kind = dict(zip(pure.wine_id, zip(kind, pure.groupby(kind).cumcount() + 1)))
    sim = dict(zip(pure.wine_id, pure.similarity))
    app = {k: list(fp.similar(int(q.wine_id), k=k).wine_id) for k in (5, 10, 20, 50)}
    rows, detail = [], []
    for b in spec["expected"]:
        exact, rel = find(b), find(b, True)
        elig = [x for x in exact if src.get(x.wine_id) == "own"]
        shown = [x for x in exact if x.wine_id in app[10]]
        ranked = [x for x in elig if x.wine_id in r_now]
        best = min(ranked, key=lambda x: r_now[x.wine_id]) if ranked else None
        if not exact:
            verdict = "COVERAGE: not in database" + (" (related wines exist)" if rel else "")
        elif shown:
            verdict = "RETURNED in top 10"
        elif not elig:
            verdict = "COVERAGE: present, but no tasting data, so never considered"
        elif not best:
            verdict = "RETRIEVAL: has tasting data but filtered out or collapsed as a duplicate"
        else:
            verdict = "RANKING: considered, ranked too low"
        ks = [str(k) for k, ids in app.items() if any(x.wine_id in ids for x in exact)]
        k_, n_ = in_kind.get(best.wine_id, ("", "")) if best else ("", "")
        rows.append((b["label"], len(exact), len(elig), verdict, r_now.get(best.wine_id) if best else None,
                     r_flavor.get(best.wine_id) if best else None, f"{k_} #{n_}" if best else "",
                     f"{sim[best.wine_id]:.3f}" if best else "", "top " + ks[0] if ks else "no"))
        for x, tag in [(x, "match") for x in exact] + [(x, "related") for x in rel if x not in exact]:
            detail.append(dict(benchmark=b["label"], role=tag, wine_id=x.wine_id, winery=x.winery, name=x.name, region=x.region,
                sources=x.sources, notes=x.n_notes, aromas=x.n_aromas, body=x.body, acidity=x.acidity, abv=x.abv, avg_usd=x.avg_usd,
                user_ratings=x.n_user, profile=src.get(x.wine_id), rank_now=r_now.get(x.wine_id), rank_flavor_only=r_flavor.get(x.wine_id),
                rank_if_all_wines_considered=r_all.get(x.wine_id), slot_pool=in_kind.get(x.wine_id)))
    a.table(rows, ["expected wine", "listings", "with tasting data", "verdict", "rank by score", "rank, flavor only", "rank in its slot type", "similarity", "app shows it at"])
    sizes = kind.value_counts()
    a.p(f"Ranks are out of {len(pure):,} considered wines ({sizes.get('region', 0):,} same-region, "
        f"{sizes.get('grape', 0):,} grape-only, {sizes.get('taste', 0):,} taste). A 10-wine list has 4 local slots (normally 2 region + 2 grape) and 6 taste slots.")
    d = pd.DataFrame(detail)
    a.save("benchmark_listings.csv", d)
    a.table(d[["benchmark", "role", "wine_id", "winery", "name", "sources", "notes", "aromas", "profile", "rank_now", "user_ratings"]].values.tolist(),
            ["benchmark", "role", "id", "producer", "name", "sources", "notes", "aromas", "profile", "rank", "user ratings"])
    for v in ("COVERAGE: not", "COVERAGE: present", "RETRIEVAL", "RANKING", "RETURNED"):
        a.stat("benchmark_" + re.sub(r"\W+", "_", v).lower(), sum(r[3].startswith(v) for r in rows))
    top = fp.similar(int(q.wine_id), k=10)
    a.p("What the app returns now:")
    top["price"] = [price_info(m)["text"] for _, m in top.iterrows()]
    a.table(top[["title", "region", "similarity", "match", "price"]].values.tolist(), ["wine", "region", "similarity", "match", "price"])
    s10, s100 = float(pure.similarity.iloc[9]), float(pure.similarity.iloc[min(99, len(pure) - 1)])
    a.p(f"Similarity at rank 1 / 10 / 100: {pure.similarity.iloc[0]:.3f} / {s10:.3f} / {s100:.3f}.")


def compare(a, previous):
    if not previous:
        return
    old = previous.get("stats", {})
    rows = [(k, old[k], v, round(v - old[k], 4)) for k, v in a.stats.items() if k in old and v != old[k]]
    a.lines += ["", f"## Changes since {previous.get('run_at')}", ""]
    a.table(rows, ["measure", "before", "now", "change"]) if rows else a.p("No measured changes.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, default=DATA_DIR / "wines.db")
    parser.add_argument("--out-dir", type=Path, default=ARTIFACT_DIR / "audit")
    parser.add_argument("--benchmarks", type=Path, default=BENCHMARKS)
    parser.add_argument("--no-retrieval", action="store_true", help="skip the recommender benchmark")
    args = parser.parse_args(argv)
    if not args.db.exists():
        parser.error(f"database not found: {args.db}")
    (args.out_dir / "history").mkdir(parents=True, exist_ok=True)
    summary = args.out_dir / "summary.json"
    previous = json.loads(summary.read_text(encoding="utf-8")) if summary.exists() else None

    a = Audit(args.db, args.out_dir)
    run_at = time.strftime("%Y-%m-%d %H:%M:%S")
    w = load_wines(a)
    volume(a, w)
    distributions(a, w)
    notes = coverage(a, w)
    formatting(a, w)
    prices(a, w)
    reliability(a, w, notes)
    sufficiency(a, w)
    split_half(a, w, notes)
    if not args.no_retrieval and not (ARTIFACT_DIR / "flavor_profiles" / "info.json").exists():
        a.p("No saved flavor profiles: benchmark skipped.")
    elif not args.no_retrieval and not args.benchmarks.exists():
        a.p("No benchmark file: benchmark skipped.")
    elif not args.no_retrieval:
        retrieval(a, w, args.benchmarks)
    compare(a, previous)
    a.conn.close()
    result = json.dumps({"run_at": run_at, "stats": a.stats}, indent=1, ensure_ascii=False)
    summary.write_text(result, encoding="utf-8")
    (args.out_dir / "history" / f"{run_at.replace(':', '').replace(' ', '_')}.json").write_text(result, encoding="utf-8")
    (args.out_dir / "report.md").write_text(
        "\n".join(["# Wine database audit", "", f"Run {run_at} on `{args.db.name}` (read-only)."] + a.lines), encoding="utf-8")
    print(f"Report: {args.out_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
