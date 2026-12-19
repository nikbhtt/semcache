"""Guards that veto a semantic hit even when the vectors are close.

The classic semantic-cache bug: "status of order 1042" and "status of order
7731" embed almost identically, so a naive cache returns the wrong customer's
answer. We refuse a hit when the numbers, emails or quoted strings differ.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"\d+(?:[.,]\d+)*")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_QUOTED = re.compile(r"\"([^\"]+)\"|'([^']+)'")
_NEGATION = re.compile(r"\b(not|no|never|don't|dont|cannot|can't|without)\b", re.I)


def entities(text: str) -> dict[str, frozenset[str]]:
    return {
        "numbers": frozenset(_NUM.findall(text)),
        "emails": frozenset(e.lower() for e in _EMAIL.findall(text)),
        "quoted": frozenset(a or b for a, b in _QUOTED.findall(text)),
        "negation": frozenset(m.lower() for m in _NEGATION.findall(text)),
    }


def veto_reason(query: str, cached: str) -> str | None:
    """Return why a hit must be refused, or None when it is safe."""
    q, c = entities(query), entities(cached)
    for key in ("numbers", "emails", "quoted"):
        if q[key] != c[key]:
            return f"{key} differ"
    if bool(q["negation"]) != bool(c["negation"]):
        return "negation differs"
    return None
