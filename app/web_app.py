"""Wine recommender app: upload a label photo (or type a name), get similar bottles.

    python -m app.web_app            # live if ANTHROPIC_API_KEY is set, else demo
    python -m app.web_app --demo     # no LLM: OCR + fuzzy match + template answers
    python -m app.web_app --share    # public link (e.g. presenting from another laptop)

Live mode: a Claude agent calls two tools - identify_wine and find_similar_wines
(flavor-profile similarity with filters) - and explains the picks. Follow-ups like
"under $20" or "a white instead" re-run the search with new filters.

Photos: Google Cloud Vision reads the label first; if that text identifies a
catalog wine, no Claude call is needed. Otherwise Claude reads the photo (with the
OCR text as a cross-check) to fill in what OCR missed. Demo mode uses OCR only.

Needs: built flavor profiles (python -m app.review_analytics); Google Cloud Vision
credentials (GOOGLE_APPLICATION_CREDENTIALS) for OCR; ANTHROPIC_API_KEY for live
mode. CLAUDE_MODEL picks the model (default claude-haiku-5-5).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import sys

import anthropic
import gradio as gr

from app.recommender import COLORS, MAX_K, STYLES, WineRecommender

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
MAX_AGENT_STEPS = 6
TOP_N = 5


# ---------------------------------------------------------------- Claude client
def _client() -> anthropic.Anthropic:
    """Same workspace header as extract_label.py, so both calls bill to the same place."""
    workspace_id = os.environ.get("ANTHROPIC_WORKSPACE_ID")
    headers = {"anthropic-workspace-id": workspace_id} if workspace_id else None
    return anthropic.Anthropic(default_headers=headers)


def live_mode_available() -> bool:
    """True if an API key is set and accepted (models.list costs no tokens)."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("No ANTHROPIC_API_KEY: running in demo mode.")
        return False
    try:
        _client().models.list(limit=1)
    except anthropic.AuthenticationError:
        print("That API key was rejected: running in demo mode.")
        return False
    except anthropic.APIConnectionError as e:
        print(f"Couldn't reach the API ({e}); trying live mode anyway.")
    return True


# ---------------------------------------------------------------- agent tools
AGENT_TOOLS = [
    {
        "name": "identify_wine",
        "description": (
            "Identify the user's wine from a label photo (image_path) or a typed name (text). "
            "A photo is read with OCR first and by Claude vision only if needed. "
            "Returns matched (bool), wine_id and a wine summary when matched; otherwise up to 3 "
            "candidates (each with a wine_id). When the photo needed Claude vision it also "
            "returns the extracted label, which find_similar_wines accepts when the bottle is "
            "not in the catalog."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path of an uploaded label photo"},
                "text": {"type": "string", "description": "Wine name typed by the user"},
            },
        },
    },
    {
        "name": "find_similar_wines",
        "description": (
            "Find wines with a similar taste to a reference wine, with optional filters. Pass "
            "wine_id for a catalog wine, or label (from identify_wine) for a bottle not in the "
            "catalog. Each result has 'why' (same region / shares grape / similar taste) and "
            "shared_flavors. Call again with new filters for follow-ups like 'cheaper', "
            "'under $20', 'a white instead' or 'something sparkling'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "wine_id": {"type": "integer"},
                "label": {"type": "object", "description": "The label object from identify_wine"},
                "k": {"type": "integer", "minimum": 1, "maximum": MAX_K},
                "max_price": {"type": "number"},
                "min_price": {"type": "number"},
                "color": {"type": "string", "enum": ["red", "white", "rose", "orange"]},
                "style": {"type": "string", "enum": sorted(STYLES)},
                "country": {"type": "string"},
            },
        },
    },
]

AGENT_SYSTEM = (
    "You are a friendly wine recommender. First identify the user's wine with identify_wine, "
    "then call find_similar_wines.\n"
    "- If identify_wine matched, use its wine_id.\n"
    "- If a photo was not matched but a label came back, call find_similar_wines with that "
    "label, and say the exact bottle isn't in the catalog so the picks are based on its grape, "
    "region and color.\n"
    "- If a typed name was not matched, don't guess: list the candidate names and ask which one "
    "they mean. When they pick one, use that candidate's wine_id.\n"
    "For follow-ups, reuse the same reference, keep earlier filters, and change only what the "
    "user asked for ('cheaper' means a max_price below the prices just shown). If no wines come "
    "back, say so and suggest loosening a filter.\n"
    "Recommend ONLY wines returned by the tools. Start with one line naming the identified wine. "
    "Then one short line per pick: name, price (or 'price n/a'), and why it fits, using its "
    "'why' and shared_flavors. Never show wine_id numbers. Keep answers short."
)


def _to_json(obj) -> str:
    return json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o))


class Agent:
    """Claude tool-use loop over the recommender's identify/recommend functions."""

    def __init__(self, recommender: WineRecommender):
        self.rec = recommender
        self.tools = {
            "identify_wine": self._identify,
            "find_similar_wines": self._recommend,
        }

    def _identify(self, image_path=None, text=None):
        if image_path:
            return self.rec.identify_photo(image_path)
        if text:
            return self.rec.identify_text(text)
        return {"error": "Give image_path or text."}

    def _recommend(self, **kwargs):
        return self.rec.recommend(**kwargs)

    def call_tool(self, name, args) -> dict:
        try:
            return self.tools[name](**(args or {}))
        except Exception as e:  # errors go back to the model instead of crashing the app
            return {"error": f"{type(e).__name__}: {e}"}

    def run(self, messages: list) -> str:
        """Run until Claude answers. ``messages`` is updated in place."""
        client = _client()
        for _ in range(MAX_AGENT_STEPS):
            resp = client.messages.create(
                model=MODEL, max_tokens=16000, system=AGENT_SYSTEM,
                tools=AGENT_TOOLS, messages=messages,
            )
            # Plain dicts (thinking blocks included, unmodified) so the history can
            # live in gr.State and be sent back next turn.
            messages.append({"role": "assistant",
                             "content": [b.model_dump(exclude_none=True) for b in resp.content]})
            if resp.stop_reason == "refusal":
                return "Sorry, I can't help with that request."
            if resp.stop_reason == "max_tokens":
                return "That answer ran too long. Try asking for fewer wines."
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text").strip()
                return text or "(no answer)"
            results = [
                {"type": "tool_result", "tool_use_id": b.id,
                 "content": _to_json(self.call_tool(b.name, b.input))}
                for b in resp.content if b.type == "tool_use"
            ]
            messages.append({"role": "user", "content": results})  # all results, one message
        return "Sorry, that took too many steps. Try asking again."


def add_user_text(messages: list, text: str) -> None:
    """Append user text; merge into the last turn if it's already a user turn."""
    if messages and messages[-1]["role"] == "user":
        last = messages[-1]
        if isinstance(last["content"], str):
            last["content"] = [{"type": "text", "text": last["content"]}]
        last["content"].append({"type": "text", "text": text})
    else:
        messages.append({"role": "user", "content": text})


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
        price = f"${r['price_usd']:.0f}" if r.get("price_usd") else "price n/a"
        flavors = ", ".join(r["shared_flavors"][:3]) or "a similar overall profile"
        lines.append(f"- **{r['wine']}** ({r['variety']}, {price}) - {r['why']}; shares {flavors}.")
    return "\n".join(lines)


def run_demo(rec: WineRecommender, text: str, image_path, state: dict) -> str:
    t = (text or "").lower().replace("rosé", "rose")
    filters = state.setdefault("filters", {})
    is_followup = bool(state.get("reference")) and not image_path and bool(FOLLOWUP_RE.search(t))

    if not is_followup:
        found = rec.identify_photo(image_path, use_claude=False) if image_path else rec.identify_text(text)
        if not found.get("matched"):
            msg = found.get("note") or found.get("error") or "I couldn't find that wine."
            if found.get("candidates"):
                msg += "\n\nClosest in the catalog:\n" + "\n".join(
                    f"- {c['wine']}" for c in found["candidates"])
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
    prices = [r["price_usd"] for r in result.get("recommendations", []) if r.get("price_usd")]
    if prices:
        state["last_median_price"] = sorted(prices)[len(prices) // 2]
    return format_picks(result, header)


# ---------------------------------------------------------------- UI
def build_app(rec: WineRecommender, live: bool) -> gr.Blocks:
    agent = Agent(rec)

    def respond(image_path, text, chat, state):
        chat = list(chat or [])
        new_image = image_path if image_path and image_path != state.get("last_image") else None
        if not new_image and not (text or "").strip():
            return "", chat, state
        chat.append({"role": "user", "content": (text or "").strip() or "(label photo)"})
        try:
            if not live:
                answer = run_demo(rec, text, new_image, state)
            else:
                # Work on a copy so a failed API call can't leave a broken conversation behind.
                msgs = copy.deepcopy(state.get("messages", []))
                content = (f"I uploaded a label photo at image_path={new_image}. " if new_image else "") \
                    + ((text or "").strip() or "Recommend similar wines.")
                add_user_text(msgs, content)
                answer = agent.run(msgs)
                state["messages"] = msgs
            if new_image:
                state["last_image"] = new_image  # only after success, so a retry re-reads it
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

    mode = f"live (Claude agent, {MODEL})" if live else "demo (no LLM: OCR + fuzzy match)"
    with gr.Blocks(title="Wine Recommender") as app:
        gr.Markdown(
            "## Wine Recommender\nUpload or snap a label, or type a wine name. Then ask "
            "follow-ups like *under $20*, *a white instead* or *something sparkling*.\n\n"
            f"*Mode: {mode} - {len(rec.fp.meta):,} wines*"
        )
        with gr.Row():
            photo = gr.Image(type="filepath", sources=["upload", "webcam"],
                             label="Label photo", height=380)
            with gr.Column(scale=2):
                try:  # Gradio 4/5 need type="messages"; newer versions use messages by default
                    chatbot = gr.Chatbot(type="messages", height=380, label="Recommendations")
                except TypeError:
                    chatbot = gr.Chatbot(height=380, label="Recommendations")
                box = gr.Textbox(show_label=False, placeholder=(
                    "e.g. Whispering Angel, or: something similar under $25"))
                with gr.Row():
                    send = gr.Button("Send", variant="primary")
                    reset = gr.Button("Start over")
        state = gr.State({})
        send.click(respond, [photo, box, chatbot, state], [box, chatbot, state])
        box.submit(respond, [photo, box, chatbot, state], [box, chatbot, state])
        reset.click(start_over, None, [photo, box, chatbot, state])
    return app


def main(argv=None):
    parser = argparse.ArgumentParser(description="Wine label -> similar bottles (Gradio app).")
    parser.add_argument("--demo", action="store_true", help="no LLM, even if a key is set")
    parser.add_argument("--share", action="store_true", help="create a public Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    live = not args.demo and live_mode_available()
    print(f"App mode: {'LIVE (' + MODEL + ')' if live else 'DEMO'}. Loading profiles...")
    rec = WineRecommender()
    build_app(rec, live).launch(share=args.share, server_port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
