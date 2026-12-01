"""HTML for the demo's screens. Every value that is not a constant goes through esc()."""

from __future__ import annotations

import base64
import html
import io
from functools import lru_cache
from pathlib import Path

from wine_recommender.recommend.cards import display_name

APP_NAME = "appname."
TAGLINE = "A matter of taste."
ASSETS = Path(__file__).parent / "assets"
BOTTLES = {"Red": "bottle-red", "White": "bottle-white", "Rosé": "bottle-rose"}
CHIPS = ("Under $25", "Cheaper", "A white instead", "Something sparkling")
# Limitations (recommend/explain.py) that rule out any claim about taste
NO_FLAVOR_CLAIM = ("Individual tasting notes are unavailable", "Tasting information is limited", "The reference wine has little or no tasting")


def esc(value) -> str:
    """Escaped, and on one line: a blank line would end an HTML block inside chat Markdown."""
    return " ".join(html.escape(str(value if value is not None else "")).split())


@lru_cache(maxsize=None)
def _uri(name: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode((ASSETS / f"{name}.svg").read_bytes()).decode()


def img(name: str, cls: str = "", alt: str = "") -> str:
    return f'<img class="{cls}" src="{_uri(name)}" alt="{esc(alt)}">'


def bottle(pick: dict, cls: str) -> str:
    return img(BOTTLES.get(color(pick), "bottle-olive"), cls)


# ---- values -----------------------------------------------------------------------
def color(wine: dict):
    return wine.get("color") or (wine.get("identity") or {}).get("color")


def name(wine: dict) -> str:
    return display_name(wine.get("wine"), wine.get("winery")) or ""


def price_label(price: dict) -> str:
    """Short, but a price that is not current never looks current. price['text'] has the detail."""
    now, past = price.get("current"), price.get("historical")
    if now:
        return price["text"]
    if not past:
        return "price n/a"
    if past["status"] == "conflicting":
        return f"past prices ${past['low_usd']:,.0f}–${past['high_usd']:,.0f}"
    return f"past price ~${past['typical_usd']:,.0f}"


def pill(pick: dict) -> str:
    pct = pick.get("similarity_pct")
    return "" if pct is None else f'<span class="pill">{esc(pct)}% similar</span>'


def shares(pick: dict) -> str:
    flavors = (pick.get("shared_flavors") or [])[:3]
    if flavors:
        return "Shares " + " ".join(f'<span class="flavor">{esc(f[:1].upper() + f[1:])}</span>' for f in flavors)
    notes = pick.get("limitations") or []
    weak = [n for n in notes if n.startswith(NO_FLAVOR_CLAIM)]
    return esc(weak[0]) if weak else "Shares a similar overall profile"


def place(wine: dict) -> str:
    return ", ".join(dict.fromkeys(p for p in (wine.get("region"), wine.get("country")) if p))


def dots(*parts) -> str:
    return esc(" · ".join(str(p) for p in parts if p))


# ---- shared chrome ------------------------------------------------------------------
def nav() -> str:
    return f"""<header class="w-nav"><button class="w-brand" data-go="home">{esc(APP_NAME)}</button>
<nav><button class="on" data-go="scan">Scan a wine</button><button data-go="chat">Ask about a wine</button>
<button data-go="home" data-scroll="how">How it works</button></nav>
<button class="w-btn w-btn-nav" data-go="scan">Scan a wine</button></header>"""


def footer(has_examples: bool) -> str:
    examples = '<button data-go="home" data-scroll="examples">Recommendations</button>' if has_examples else ""
    return f"""<footer class="w-footer"><div class="w-footer-top"><div class="w-footer-brand"><p class="w-brand">{esc(APP_NAME)}</p>
<p>{esc(TAGLINE)}</p></div><div class="w-footer-col"><p class="tagline">Explore</p><button data-go="scan">Scan a wine</button>
<button data-go="chat">Ask about a wine</button>{examples}</div><div class="w-footer-col"><p class="tagline">Help</p>
<button data-go="home" data-scroll="how">How it works</button></div></div><hr>
<p class="caption">Please enjoy wine responsibly. Must be of legal drinking age.</p></footer>"""


def page_header(eyebrow: str, title: str, subtitle: str = "") -> str:
    sub = f'<p class="heading-italic">{esc(subtitle)}</p>' if subtitle else ""
    return f'<div class="w-page-header"><p class="tagline">{esc(eyebrow).replace(" · ", "&nbsp; · &nbsp;")}</p><h1>{esc(title)}</h1>{sub}</div>'


# ---- home -----------------------------------------------------------------------------
def wine_card(pick: dict, title_html: str, note: str) -> str:
    return f"""<article class="w-card"><div class="w-card-img">{bottle(pick, "")}</div><div class="w-card-body">
<p class="tagline">{dots(color(pick), pick.get("region"))}</p><h3>{title_html}</h3><p class="caption">{esc(note)}</p>
<div class="w-card-foot">{pill(pick)}<span class="w-price" title="{esc(pick["price"]["text"])}">{esc(price_label(pick["price"]))}</span></div>
</div></article>"""


def home(examples: list) -> str:
    """``examples``: [(reference wine, pick)] straight from the recommender, or []."""
    steps = [("Snap or upload", "Take a photo of the label with your camera, or upload one from your device."),
             ("Refine in chat", "Narrow the picks with plain requests: “under $25”, “a white instead” or “something sparkling”."),
             ("Get similar wines", "See the top 5 similar wines, each with a similarity score and why it fits.")]
    step_html = "".join(f'<div class="w-step"><p class="w-num">0{i}</p><h3>{esc(t)}</h3><p>{esc(b)}</p></div>'
                        for i, (t, b) in enumerate(steps, 1))
    row = "".join(wine_card(p, esc(name(p)), f"Similar to {name(ref)}") for ref, p in examples)
    example_html = f"""<section class="w-section" id="examples"><p class="tagline">Example recommendations</p>
<h2>Wines worth a second look</h2><div class="w-grid">{row}</div></section>""" if examples else ""
    corners = "".join(img(f"corner-{c}", f"corner {c}") for c in ("tl", "tr", "bl", "br"))
    return f"""<section class="w-hero"><div class="w-hero-copy"><p class="tagline">{esc(TAGLINE.rstrip("."))}</p>
<h1>Discover your<br><em>next favourite.</em></h1>
<p class="text-large">Snap or upload a photo of any wine label, or type a name. We'll identify the bottle and find similar wines you'll love.</p>
<button class="w-cta" data-go="scan">{img("camera-lg")}<span class="heading-sub">Scan a wine</span>
<span class="w-cta-sub">Discover what's behind the label.</span><span class="tagline">Open camera {img("arrow-sm")}</span></button>
<div class="w-tiles"><button class="w-tile" data-go="scan">{img("upload")}Upload a photo</button>
<button class="w-tile sage" data-go="chat">{img("chat")}Ask in chat</button></div></div>
<div class="w-finder">{img("bottle-hero", "bottle", "A wine bottle in a camera viewfinder")}{corners}
<p class="w-detected">{img("dot")}Label detected</p></div></section>
<section class="w-section" id="how"><p class="tagline">How it works</p><h2>From label to recommendation in seconds</h2>
<div class="w-steps">{step_html}</div></section>{example_html}"""


# ---- scan -----------------------------------------------------------------------------
DROP_TOP = f"""<div class="w-drop"><span class="w-drop-icon">{img("upload-lg")}</span><h3>Upload a photo</h3>
<p>Drag a photo here, or browse your device.</p><p class="caption">JPG or PNG</p></div>"""
TIPS = '<div class="w-tips"><h3>For the best result</h3>' + "".join(
    f'<p><span>{img("check")}</span>{t}</p>' for t in
    ("Use good, even lighting", "Include the whole front label", "Avoid glare and reflections")) + "</div>"
NEXT = "<p class=\"caption\">Next, we'll read the label and open a chat so you can ask about the wine.</p>"


SCAN_FRAME = "".join(img(f"scan-{c}", f"corner {c}") for c in ("tl", "tr", "bl", "br")) + (
    '<p class="w-hint">Fill the frame with the wine label</p>')

# ---- chat -------------------------------------------------------------------------------
def thumbnail(path) -> str:
    """The user's photo as a small data: URI ('' if it cannot be read)."""
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((560, 560))
            out = io.BytesIO()
            im.save(out, "JPEG", quality=82)
        return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()
    except Exception:
        return ""


def user_bubble(text: str, thumb: str = "") -> str:
    photo = f'<img class="w-photo" src="{thumb}" alt="Your label photo">' if thumb else ""
    return f'<div class="w-user">{photo}<p>{esc(text)}</p></div>'


def pick_card(pick: dict, ref: str) -> str:
    return f"""<div class="w-pick"><span class="w-thumb">{bottle(pick, "")}</span><div class="w-pick-body">
<div class="w-pick-top"><a class="w-pick-name" href="#pick-{ref}">{esc(name(pick))}</a>{pill(pick)}</div>
<p class="w-meta">{dots(pick.get("variety"), price_label(pick["price"]))}</p>
<p>{esc(pick.get("explanation") or pick.get("why"))}</p><p class="w-shares">{shares(pick)}</p></div></div>"""


def _limit(result: dict) -> str:
    f = result.get("price_filter") or {}
    return " and ".join(f"{word} ${f[key]:,.2f}".removesuffix(".00") for word, key in (("under", "max_usd"), ("over", "min_usd")) if f.get(key) is not None)


def answer(result: dict, found, turn: int, agent_text: str = "") -> str:
    """An assistant reply built from recommender data. ``found``: the wine identified this turn, or None."""
    picks, notes = result.get("recommendations") or [], []
    title = "Updated picks"
    if found:
        about = ", ".join(x for x in (found.get("variety"), found.get("region")) if x)
        title = f"Found: {name(found)}" + (f" ({about})" if about else "")
    limit = _limit(result)
    if picks:
        line = (f"Here are the {len(picks)} most similar wines" if len(picks) > 1 else "Here is the most similar wine")
        line += (f" with past prices {limit}" if limit else "") + ", ranked by similarity."
    else:
        line = result.get("note") or "No similar wines found."
    note = (result.get("reference") or {}).get("note")
    if note:
        line += " " + note
    if result.get("note") and picks:
        notes.append(result["note"])
    if picks and result.get("score_info"):
        notes.append(result["score_info"]["description"])
    if result.get("price_note"):
        notes.append(f"Limit: {limit}. {result['price_note']}" if limit else result["price_note"])
    extra = "".join(f'<p class="caption">{esc(n)}</p>' for n in notes)
    if agent_text:
        extra += f'<details class="caption"><summary>The assistant\'s full answer</summary>{"<br>".join(esc(x) for x in agent_text.splitlines())}</details>'
    cards = "".join(pick_card(p, f"{turn}-{i}") for i, p in enumerate(picks))
    out = f'<div class="w-answer"><div class="w-found"><p class="w-found-title">{esc(title)}</p><p>{esc(line)}</p></div>{cards}{extra}</div>'
    return " ".join(out.split("\n"))


def sidebar(wine, thumb: str) -> str:
    if not wine:
        return f"""<p class="tagline">Scanned wine</p><div class="w-side-img">{img("bottle-olive", "bottle")}</div>
<p>No wine yet. Scan a label, or type a wine name.</p>"""
    photo = f'<img class="photo" src="{thumb}" alt="Your label photo">' if thumb else (
        img("bottle-scanned", "bottle") if color(wine) in (None, "Red") else bottle(wine, "bottle"))
    rows = "".join(f'<p class="w-row"><span>{k}</span><b>{esc(v)}</b></p>'
                   for k, v in (("Region", place(wine)), ("Variety", wine.get("variety"))) if v)
    return f"""<p class="tagline">{"Scanned wine" if thumb else "Your wine"}</p><div class="w-side-img">{photo}</div>
<h3>{esc(name(wine))}</h3>{rows}"""


# ---- pick details -------------------------------------------------------------------------
def details(result: dict, ref_name: str, turn: int, index: int) -> str:
    picks = result["recommendations"]
    p = picks[index]
    chips = "".join(f'<span class="flavor">{esc(f[:1].upper() + f[1:])}</span>' for f in p.get("shared_flavors") or [])
    shared = f'<div class="w-shared"><h3>Shares with {esc(ref_name)}</h3><div>{chips}</div></div>' if chips else (
        f'<div class="w-shared"><p>{shares(p)}</p></div>')
    others = "".join(wine_card(q, f'<a href="#pick-{turn}-{i}">{esc(name(q))}</a>', q.get("variety") or "")
                     for i, q in enumerate(picks) if i != index)
    more = f"""<section class="w-section"><p class="tagline">More picks</p><h2>Also similar to {esc(ref_name)}</h2>
<div class="w-grid">{others}</div></section>""" if others else ""
    return f"""<section class="w-details"><div class="w-details-img">{img("bottle-detail", "", "Illustration of a wine bottle")}</div>
<div class="w-details-info"><p class="tagline"><button data-go="home">Home</button> / <button data-go="chat">Similar wines</button></p>
<div class="w-match">{pill(p)}<span>{dots(p.get("variety"), place(p))}</span></div><h1>{esc(name(p))}</h1>
<p class="heading-italic">{esc(p.get("explanation") or p.get("why"))}</p>
<div class="w-actions"><span class="heading-sub" title="{esc(p["price"]["text"])}">{esc(price_label(p["price"]))}</span>
<button class="w-btn" data-go="chat">Back to chat</button><button class="w-btn ghost" data-go="scan">Scan another wine</button></div>
<p class="caption">{esc(p["price"]["text"])}</p>{shared}</div></section>{more}"""
