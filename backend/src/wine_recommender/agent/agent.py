from __future__ import annotations

import json
import os

import anthropic

from wine_recommender.recommend.recommender import MAX_K, STYLES, WineRecommender

MODEL = os.environ.get("CLAUDE_MODEL", "claude-haiku-5-5")
MAX_AGENT_STEPS = 6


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
                "image_path": {
                    "type": "string",
                    "description": "Path of an uploaded label photo",
                },
                "text": {
                    "type": "string",
                    "description": "Wine name typed by the user",
                },
            },
        },
    },
    {
        "name": "find_similar_wines",
        "description": (
            "Find wines similar to a reference wine in flavor, grapes and region, with optional filters. Pass "
            "wine_id for a catalog wine, or label (from identify_wine) for a bottle not in the "
            "catalog. Each result has similarity_pct (a similarity score), an explanation, and its "
            "limitations. Call again with new filters for follow-ups like 'cheaper', "
            "'under $20', 'a white instead' or 'something sparkling'."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "wine_id": {"type": "integer"},
                "label": {
                    "type": "object",
                    "description": "The label object from identify_wine",
                },
                "k": {"type": "integer", "minimum": 1, "maximum": MAX_K},
                "max_price": {
                    "type": "number",
                    "description": "USD. Compared with a verified current price when there is one, otherwise with a "
                    "historical estimate, so it is not a current budget limit.",
                },
                "min_price": {"type": "number", "description": "USD, same basis as max_price."},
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
    "user asked for ('cheaper' means a max_price below the past prices just shown; say they are past prices). If no wines come "
    "back, say so and suggest loosening a filter.\n"
    "Recommend ONLY wines returned by the tools. Start with one line naming the identified wine. "
    "Then one short line per pick: name, similarity_pct as 'similarity score NN%' (copy it exactly; it is not a chance of liking the wine), "
    "price.text copied word for word, and why it fits, rephrasing only what its explanation says, in the order "
    "returned. Never add a flavor, grape, region or other characteristic the tools did not return, and keep any "
    "statement that tasting notes are limited or unavailable. Prices: unless "
    "price.is_current is true, a price is historical. Never call it current or say the wine costs, sells for "
    "or is available at it. Never convert, average, adjust or estimate a price, and never state a price, shop "
    "or availability the tools did not return. If a result has price_note, always include it word for word: a price limit is a historical estimate, so never say a wine fits the user's budget unless price.is_current. Never show wine_id numbers. Keep answers short."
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
        result = self.rec.recommend(**kwargs)
        # The frontend blocks repeat this; the model needs only the short form.
        blocks = {"identity", "characteristics", "ratings", "pricing", "recommendation", "why"}
        short = lambda d: {k: v for k, v in d.items() if k not in blocks}
        return {**result, **{k: short(result[k]) for k in ("reference",) if k in result},
                **({"recommendations": [short(p) for p in result["recommendations"]]} if "recommendations" in result else {})}

    def call_tool(self, name, args) -> dict:
        try:
            return self.tools[name](**(args or {}))
        except (
            Exception
        ) as e:  # errors go back to the model instead of crashing the app
            return {"error": f"{type(e).__name__}: {e}"}

    def run(self, messages: list) -> str:
        """Run until Claude answers. ``messages`` is updated in place."""
        client = _client()
        for _ in range(MAX_AGENT_STEPS):
            resp = client.messages.create(
                model=MODEL,
                max_tokens=16000,
                system=AGENT_SYSTEM,
                tools=AGENT_TOOLS,
                messages=messages,
            )
            # Plain dicts (thinking blocks included, unmodified) so the history can
            # live in gr.State and be sent back next turn.
            messages.append(
                {
                    "role": "assistant",
                    "content": [b.model_dump(exclude_none=True) for b in resp.content],
                }
            )
            if resp.stop_reason == "refusal":
                return "Sorry, I can't help with that request."
            if resp.stop_reason == "max_tokens":
                return "That answer ran too long. Try asking for fewer wines."
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text").strip()
                return text or "(no answer)"
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": b.id,
                    "content": _to_json(self.call_tool(b.name, b.input)),
                }
                for b in resp.content
                if b.type == "tool_use"
            ]
            messages.append(
                {"role": "user", "content": results}
            )  # all results, one message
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
