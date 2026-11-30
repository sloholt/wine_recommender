from __future__ import annotations

import argparse
import copy
import re
import sys
from typing import Optional

import anthropic
import gradio as gr

from wine_recommender.agent.agent import (
    MODEL,
    Agent,
    add_user_text,
    live_mode_available,
)
from wine_recommender.recommend.recommender import COLORS, STYLES, WineRecommender
from wine_recommender.api.service import WineService
from wine_recommender.recommend.cards import display_name

TOP_N = 5
PRICE_NOTICE = (
    "**About prices:** amounts marked *past price* come from old reviews and lists of unknown date. "
    "They are not what a wine costs today and say nothing about availability. Only amounts marked "
    "*current price*, with a shop and a date, were checked recently. A limit such as *under $20* is applied to these past "
    "prices unless a current one exists, so it is an estimate, not a budget guarantee."
)

# ---------------------------------------------------------------- demo mode (no LLM)
FOLLOWUP_RE = re.compile(
    r"\b(under|below|less than|cheaper|over|above|more than|instead|another|more|similar|"
    r"recommend|reset|clear|red|white|rose|orange|sparkling|still|dessert|fortified)\b|<|>|\$"
)


def format_picks(result: dict, header: str) -> str:
    """Template answer: one line per pick, like the live agent's."""
    if result.get("error"):
        return result["error"]
    lines = [header]
    if result.get("reference", {}).get("note"):
        lines.append(f"_{result['reference']['note']}_")
    if not result.get("recommendations"):
        return "\n".join(lines + [result.get("note") or "No similar wines found."])
    lines.append("")
    for r in result["recommendations"]:
        price = r["price"]["text"]
        name = display_name(r["wine"], r["winery"])
        lines.append(f"- **{name}** - similarity score {r['similarity_pct']}% ({r['variety']}) - {price}. {r['explanation']}")
    lines += ["", f"_{result['score_info']['description']}_"]
    if result.get("price_note"):
        limit = " and ".join(
            f"{word} ${result['price_filter'][key]:g}"
            for word, key in (("under", "max_usd"), ("over", "min_usd"))
            if result["price_filter"][key] is not None
        )
        lines += ["", f"_Limit: {limit}. {result['price_note']}_"]
    return "\n".join(lines)


def comparable_price(price: dict):
    """The amount price filters use for a wine (see pricing.rules.filter_prices)."""
    now, past = price["current"], price["historical"]
    if now and now["currency"] == "USD":
        return now["amount"]
    return past["typical_usd"] if past and past["reliable"] else None


def run_demo(rec: WineRecommender, text: str, image_path, state: dict) -> str:
    t = (text or "").lower().replace("rosé", "rose")
    filters = state.setdefault("filters", {})
    is_followup = (
        bool(state.get("reference")) and not image_path and bool(FOLLOWUP_RE.search(t))
    )

    if not is_followup:
        found = (
            rec.identify_photo(image_path, use_claude=False)
            if image_path
            else rec.identify_text(text)
        )
        if not found.get("matched"):
            msg = (
                found.get("note") or found.get("error") or "I couldn't find that wine."
            )
            if found.get("candidates"):
                msg += "\n\nClosest in the catalog:\n" + "\n".join(
                    f"- {c['wine']}" for c in found["candidates"]
                )
                msg += "\n\nType the full name to pick one."
            return msg
        state["reference"] = {"wine_id": found["wine_id"]}
        filters.clear()
        header = f"Found: **{found['wine']['wine']}** ({found['wine']['variety']}, {found['wine']['region']})"
        name_words = set((found["wine"]["wine"] or "").lower().split())
    else:
        header, name_words = "Updated picks:", set()

    if re.search(r"\b(reset|clear)\b", t):
        filters.clear()
    if m := re.search(r"(?:under|below|less than|<)\s*\$?(\d+(?:\.\d+)?)", t):
        filters["max_price"] = float(m.group(1))
    elif "cheaper" in t and state.get("last_median_price"):
        filters["max_price"] = round(0.8 * state["last_median_price"], 2)
    if m := re.search(r"(?:over|above|more than|>)\s*\$?(\d+(?:\.\d+)?)", t):
        filters["min_price"] = float(m.group(1))
    for word in COLORS:
        if word not in name_words and re.search(rf"\b{word}\b", t):
            filters["color"] = word
    for word in STYLES:
        if word not in name_words and re.search(rf"\b{word}\b", t):
            filters["style"] = word

    result = rec.recommend(**state["reference"], k=TOP_N, **filters)
    prices = [
        amount
        for r in result.get("recommendations", [])
        if (amount := comparable_price(r["price"])) is not None
    ]
    if prices:
        state["last_median_price"] = sorted(prices)[len(prices) // 2]
    return format_picks(result, header)


# ---------------------------------------------------------------- UI
def build_app(rec: WineRecommender, live: bool) -> gr.Blocks:
    agent = Agent(rec)

    def respond(image_path, text, chat, state):
        chat = list(chat or [])
        new_image = (
            image_path if image_path and image_path != state.get("last_image") else None
        )
        if not new_image and not (text or "").strip():
            return "", chat, state
        chat.append(
            {"role": "user", "content": (text or "").strip() or "(label photo)"}
        )
        try:
            if not live:
                answer = run_demo(rec, text, new_image, state)
            else:
                # Work on a copy so a failed API call can't leave a broken conversation behind.
                msgs = copy.deepcopy(state.get("messages", []))
                content = (
                    f"I uploaded a label photo at image_path={new_image}. "
                    if new_image
                    else ""
                ) + ((text or "").strip() or "Recommend similar wines.")
                add_user_text(msgs, content)
                answer = agent.run(msgs)
                state["messages"] = msgs
            if new_image:
                state["last_image"] = (
                    new_image  # only after success, so a retry re-reads it
                )
        except anthropic.RateLimitError:
            answer = "The service is busy right now. Please try again in a moment."
        except anthropic.APIConnectionError:
            answer = "Couldn't reach the recommendation service. Check the connection and retry."
        except Exception as e:
            answer = f"Something went wrong: {type(e).__name__}: {e}"
        chat.append({"role": "assistant", "content": answer})
        return "", chat, state

    def start_over():
        return None, "", [], {}

    mode = (
        f"live (Claude agent, {MODEL})" if live else "demo (no LLM: OCR + fuzzy match)"
    )
    with gr.Blocks(title="Wine Recommender") as app:
        gr.Markdown(
            "## Wine Recommender\nUpload or snap a label, or type a wine name. Then ask "
            "follow-ups like *under $20*, *a white instead* or *something sparkling*.\n\n"
            f"*Mode: {mode} - {len(rec.fp.meta):,} wines*\n\n{PRICE_NOTICE}"
        )
        with gr.Row():
            photo = gr.Image(
                type="filepath",
                sources=["upload", "webcam"],
                label="Label photo",
                height=380,
            )
            with gr.Column(scale=2):
                # latex_delimiters=[]: otherwise text between two "$" prices renders as math
                try:  # Gradio 4/5 need type="messages"; newer versions use messages by default
                    chatbot = gr.Chatbot(
                        type="messages", height=380, label="Recommendations", latex_delimiters=[]
                    )
                except TypeError:
                    chatbot = gr.Chatbot(height=380, label="Recommendations", latex_delimiters=[])
                box = gr.Textbox(
                    show_label=False,
                    placeholder=(
                        "e.g. Whispering Angel, or: something similar under $25"
                    ),
                )
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    reset = gr.Button("Start over")
        state = gr.State({})
        send.click(respond, [photo, box, chatbot, state], [box, chatbot, state])
        box.submit(respond, [photo, box, chatbot, state], [box, chatbot, state])
        reset.click(start_over, None, [photo, box, chatbot, state])

        # JSON endpoints for the web frontend (@gradio/client): /search, /wine, /recommend
        service = WineService(rec)

        def search(text: str) -> dict:
            return service.search(text)

        def wine(wine_id: int) -> dict:
            return service.wine(wine_id)

        def recommend(
            wine_id: int, k: int = 5, max_price: Optional[float] = None, min_price: Optional[float] = None,
            color: Optional[str] = None, style: Optional[str] = None, country: Optional[str] = None,
        ) -> dict:
            return service.recommend(wine_id, k, max_price, min_price, color, style, country)

        for endpoint in (search, wine, recommend):
            gr.api(endpoint, api_name=endpoint.__name__)
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Wine label -> similar bottles (Gradio app)."
    )
    parser.add_argument(
        "--demo", action="store_true", help="no LLM, even if a key is set"
    )
    parser.add_argument(
        "--share", action="store_true", help="create a public Gradio link"
    )
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    live = not args.demo and live_mode_available()
    print(
        f"App mode: {'LIVE (' + MODEL + ')' if live else 'DEMO'}. Loading profiles..."
    )
    rec = WineRecommender()
    build_app(rec, live).launch(share=args.share, server_port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
