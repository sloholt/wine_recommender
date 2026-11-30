"""One name per grape, for similarity and display.

Applied when profiles are used: the database and the saved profiles keep the names
their sources used. Only exact synonyms: 'Garnacha Blanca' is a different grape.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

_SAME_GRAPE = {
    "Vermentino": ["Rolle"],
    "Grenache": ["Garnacha"],
    "Syrah": ["Shiraz"],
    "Tempranillo": ["Tinta Roriz", "Aragonez", "Aragonês"],
    "Mourvèdre": ["Monastrell"],
    "Zinfandel": ["Primitivo"],
    "Pinot Gris": ["Pinot Grigio"],
}


def _key(name) -> str:
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    return re.sub(r"[^a-z0-9]+", " ", text).strip()


GRAPE_NAMES = {_key(n): main for main, others in _SAME_GRAPE.items() for n in [main, *others]}


def canonical_grape(name: str) -> str:
    """'Rolle' -> 'Vermentino'; any other name unchanged."""
    return GRAPE_NAMES.get(_key(name), name)


def grape_list(text) -> list:
    """The different grapes in an 'A|B|C' string, in order, each once."""
    if not isinstance(text, str):
        return []
    found = {}
    for name in map(str.strip, text.split("|")):
        if name:
            found.setdefault(_key(canonical_grape(name)), canonical_grape(name))
    return list(found.values())


def variety_text(variety: Optional[str], grapes) -> Optional[str]:
    """What to show for a wine: every documented grape, main one first, never proportions.

    One grape, or none documented: the variety label as it is.
    """
    names = grape_list(grapes)
    label = variety if isinstance(variety, str) and variety else None
    if len(names) < 2:
        raw = grapes.split("|") if isinstance(grapes, str) else []
        # 'Primitivo-Zinfandel' is one grape under two names, not a blend
        return names[0] if len(raw) > 1 and names and label == "-".join(raw) else label
    keys = [_key(n) for n in names]
    main = _key(canonical_grape(label)) if label else None
    if main in keys:
        names.insert(0, names.pop(keys.index(main)))
        return ", ".join(names)
    if label is None or label == "-".join(grapes.split("|")):
        return ", ".join(names)
    return f"{label} ({', '.join(names)})"
