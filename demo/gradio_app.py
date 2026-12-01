from __future__ import annotations

import argparse
import copy
import html
import json
import re
import sys
from pathlib import Path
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

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from demo.ui import components as ui
from demo.ui import theme

TOP_N = 5
PRICE_NOTICE = (
    "**About prices:** amounts marked *past price* come from old reviews and lists of unknown date. "
    "They are not what a wine costs today and say nothing about availability. Only amounts marked "
    "*current price*, with a shop and a date, were checked recently. A limit such as *under $20* is applied to these past "
    "prices unless a current one exists, so it is an estimate, not a budget guarantee."
)

# demo mode (no LLM)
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
        lines.append(
            f"- **{name}** - similarity score {r['similarity_pct']}% ({r['variety']}) - {price}. {r['explanation']}"
        )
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
        state["found"] = found["wine"]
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
    state["result"] = result
    return format_picks(result, header)


EXAMPLES = (
    "Tignanello",
    "Cloudy Bay Sauvignon Blanc",
    "Whispering Angel",
    "Beaux Freres Pinot Noir",
)


def example_picks(rec) -> list:
    """Real top picks for the home page: [(reference wine, pick)]. Anything unavailable is left out."""
    out = []
    for text in EXAMPLES:
        try:
            found = rec.identify_text(text)
            picks = (
                rec.recommend(wine_id=found["wine_id"], k=1)["recommendations"]
                if found.get("matched")
                else []
            )
            if picks:
                out.append((found["wine"], picks[0]))
        except Exception as e:
            print(f"Home example skipped ({text}): {type(e).__name__}: {e}")
    return out


def live_results(messages: list) -> tuple:
    """(wine found, last recommendation) from this visitor's own tool calls; None where there was none.

    The single Agent is shared by every visitor, so results are read from the
    conversation saved in gr.State instead of from the agent."""
    names, found, result = {}, None, None
    for message in messages:
        for block in message["content"] if isinstance(message["content"], list) else []:
            if block.get("type") == "tool_use":
                names[block["id"]] = block["name"]
            elif block.get("type") == "tool_result":
                data = json.loads(block["content"])
                tool = names.get(block["tool_use_id"])
                if tool == "identify_wine" and data.get("matched"):
                    found = data["wine"]
                elif tool == "find_similar_wines" and "recommendations" in data:
                    result = data
    return found, result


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
                state["last_image"] = new_image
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

    SCREENS = ("home", "scan", "chat", "details")

    def go(step):
        return [step, *(gr.update(visible=step == s) for s in SCREENS)]

    def view(state, pending=None):
        out = []
        for i, t in enumerate(state.get("turns", [])):
            out.append(
                {"role": "user", "content": ui.user_bubble(t["text"], t["thumb"])}
            )
            if t["result"] is not None:
                reply = ui.answer(t["result"], t["found"], i)
            else:
                reply = html.escape(
                    t["answer"], quote=False
                )  # Markdown formatting only, never HTML
            out.append({"role": "assistant", "content": reply})
        if pending:
            out += [
                {"role": "user", "content": ui.user_bubble(*pending)},
                {"role": "assistant", "content": "Looking for similar wines…"},
            ]
        return out

    def panels(state):
        wine = state.get("wine")
        title = "Ask about this wine" if wine else "Ask about a wine"
        return (
            ui.page_header("Step 2 of 2  ·  Ask anything", title),
            ui.sidebar(wine, state.get("wine_thumb", "")),
            gr.update(visible=bool(wine)),
        )

    def submit(image_path, text, chat, state):
        """Show the message at once, run respond(), then show its answer."""
        new_image = is_new(image_path, state)
        if not new_image and not (text or "").strip():
            yield (text, chat, state, view(state), *panels(state))
            return
        thumb = ui.thumbnail(image_path) if new_image else ""
        shown = (text or "").strip() or ("" if thumb else "(label photo)")
        yield "", chat, state, view(state, (shown, thumb)), *panels(state)
        state.pop("found", None)
        state.pop("result", None)
        before = len(state.get("messages", []))
        cleared, chat, state = respond(image_path, text, chat, state)
        found, result = state.get("found"), state.get("result")
        if live:
            new = state.get("messages", [])[max(0, before - 1) :]
            found, result = live_results(new)
        if result is not None and result.get("error"):
            result = None
        if found:
            state["wine"], state["wine_thumb"] = found, thumb
        state.setdefault("turns", []).append(
            {
                "text": shown,
                "thumb": thumb,
                "answer": chat[-1]["content"],
                "found": found,
                "result": result,
                "wine": state.get("wine"),
            }
        )
        yield cleared, chat, state, view(state), *panels(state)

    def is_new(path, state):
        return bool(path and path != state.get("last_image"))

    def submit_photo(path, text, chat, state):
        if is_new(path, state):
            yield from submit(path, text, chat, state)
        else:
            yield (gr.skip(),) * 7

    def restart():
        image, text, chat, state = start_over()
        return (image, text, chat, state, view(state), *panels(state), *go("scan"))

    def rescan(state):
        state.pop("last_image", None)  # so the same label can be scanned again
        return (None, state, *go("scan"))

    def open_pick(ref, state):
        try:
            turn, index = (int(n) for n in ref.split("-"))
            t = state["turns"][turn]
            wine = t["wine"] or {}
            page = ui.details(t["result"], ui.name(wine) or "your wine", turn, index)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            return (gr.skip(),) * (2 + len(SCREENS))
        return (page, *go("details"))

    examples = example_picks(rec)
    to_top = "() => window.scrollTo(0, 0)"
    to_latest = "() => { const m = document.querySelectorAll('#chat .w-user'); m[m.length - 1]?.scrollIntoView({block: 'start'}); }"
    quiet = {"show_progress": "hidden", "api_visibility": "private"}
    with gr.Blocks(title="Wine Recommender", fill_width=True) as app:
        step, state, chat = gr.State("home"), gr.State({}), gr.State([])
        gr.HTML(ui.nav(), apply_default_css=False)
        with gr.Row(elem_id="events"):
            to_home, to_scan, to_chat, to_pick = (
                gr.Button(n, elem_id=f"go-{n}")
                for n in ("home", "scan", "chat", "pick")
            )
            pick_ref = gr.Textbox(show_label=False, container=False)
        with gr.Column(elem_classes="screen") as home:
            gr.HTML(ui.home(examples), apply_default_css=False)
        with gr.Column(elem_classes="screen", visible=False) as scan:
            gr.HTML(
                ui.page_header(
                    "Step 1 of 2  ·  Show us the bottle",
                    "Scan a wine",
                    "Take a photo of the label, or upload one from your device.",
                ),
                apply_default_css=False,
            )
            with gr.Row(elem_id="capture"):
                with gr.Column(elem_id="camera-panel", min_width=0):
                    photo = gr.Image(
                        type="filepath",
                        sources=["webcam"],
                        show_label=False,
                        elem_id="photo",
                        buttons=[],
                        height=592,
                    )
                    gr.HTML(
                        ui.SCAN_FRAME, elem_id="scan-frame", apply_default_css=False
                    )
                with gr.Column(elem_id="capture-side", min_width=0):
                    with gr.Column(elem_id="dropzone"):
                        gr.HTML(ui.DROP_TOP, apply_default_css=False)
                        choose = gr.UploadButton(
                            "Choose a photo",
                            file_types=["image"],
                            elem_id="choose",
                            scale=0,
                        )
                    gr.HTML(ui.TIPS, apply_default_css=False)
                    gr.HTML(ui.NEXT, apply_default_css=False)
        with gr.Column(elem_classes="screen", visible=False) as talk:
            chat_header = gr.HTML(
                ui.page_header("Step 2 of 2  ·  Ask anything", "Ask about a wine"),
                apply_default_css=False,
            )
            with gr.Row(elem_id="chat-layout"):
                with gr.Column(elem_id="conversation", min_width=0):

                    options = dict(
                        show_label=False,
                        latex_delimiters=[],
                        elem_id="chat",
                        autoscroll=False,
                        layout="bubble",
                        group_consecutive_messages=False,
                        avatar_images=(None, str(ui.ASSETS / "avatar.svg")),
                        placeholder="Type a wine name to find similar bottles, for example Whispering Angel.",
                    )
                    try:
                        chatbot = gr.Chatbot(type="messages", **options)
                    except TypeError:
                        chatbot = gr.Chatbot(**options)
                    with gr.Row(elem_id="chips", visible=False) as chips:
                        chip_buttons = [gr.Button(c, size="sm") for c in ui.CHIPS]
                    with gr.Row(elem_id="composer"):
                        add_photo = gr.Button(
                            "Scan a label",
                            icon=ui.ASSETS / "camera.svg",
                            elem_id="add-photo",
                        )
                        box = gr.Textbox(
                            show_label=False,
                            container=False,
                            elem_id="box",
                            lines=1,
                            max_lines=1,
                            placeholder="e.g. something similar under $25, or a white instead",
                        )
                        send = gr.Button(
                            "Send",
                            icon=ui.ASSETS / "send.svg",
                            variant="primary",
                            elem_id="send",
                        )
                    gr.Markdown(PRICE_NOTICE, elem_id="price-notice")
                with gr.Column(elem_id="sidebar", min_width=0):
                    side = gr.HTML(
                        ui.sidebar(None, ""),
                        elem_id="side-html",
                        apply_default_css=False,
                    )
                    reset = gr.Button("Start over", elem_id="reset")
        with gr.Column(elem_classes="screen", visible=False) as detail:
            detail_html = gr.HTML(apply_default_css=False)
        gr.HTML(ui.footer(bool(examples)), apply_default_css=False)

        screens = [step, home, scan, talk, detail]
        shown = [box, chat, state, chatbot, chat_header, side, chips]
        to_home.click(lambda: go("home"), None, screens, **quiet)
        to_chat.click(lambda: go("chat"), None, screens, **quiet).then(
            None, None, None, js=to_latest
        )
        for button in (to_scan, add_photo):
            button.click(rescan, [state], [photo, state, *screens], **quiet).then(
                None, None, None, js=to_top
            )
        to_pick.click(
            open_pick,
            [pick_ref, state],
            [detail_html, *screens],
            js="(ref, state) => [window.winePick, state]",
            **quiet,
        ).then(None, None, None, js=to_top)
        choose.upload(lambda path: path, [choose], [photo], **quiet)
        photo.change(
            lambda p, s: go("chat") if is_new(p, s) else [gr.skip()] * 5,
            [photo, state],
            screens,
            **quiet,
        ).then(submit_photo, [photo, box, chat, state], shown, **quiet).then(
            None, None, None, js=to_latest
        )
        for trigger in (send.click, box.submit):
            trigger(submit, [photo, box, chat, state], shown, **quiet).then(
                None, None, None, js=to_latest
            )
        for button, text in zip(chip_buttons, ui.CHIPS):
            button.click(
                lambda p, c, s, text=text: (yield from submit(p, text, c, s)),
                [photo, chat, state],
                shown,
                **quiet,
            ).then(None, None, None, js=to_latest)
        reset.click(restart, None, [photo, *shown, *screens], **quiet).then(
            None, None, None, js=to_top
        )

        # JSON endpoints for the web frontend (@gradio/client): /search, /wine, /recommend
        service = WineService(rec)

        def search(text: str) -> dict:
            return service.search(text)

        def wine(wine_id: int) -> dict:
            return service.wine(wine_id)

        def recommend(
            wine_id: int,
            k: int = 5,
            max_price: Optional[float] = None,
            min_price: Optional[float] = None,
            color: Optional[str] = None,
            style: Optional[str] = None,
            country: Optional[str] = None,
        ) -> dict:
            return service.recommend(
                wine_id, k, max_price, min_price, color, style, country
            )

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
    build_app(rec, live).launch(
        share=args.share,
        server_port=args.port,
        theme=theme.theme(),
        head=theme.head(),
        footer_links=[],
        favicon_path=Path(__file__).parent / "ui" / "assets" / "favicon.png",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
