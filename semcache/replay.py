"""Replay a prompt log through the cache to estimate savings and tune the threshold.

Log format (JSON lines): {"tenant", "model", "prompt", "response", "tokens_in",
"tokens_out", optional "intent"}. When "intent" is present, a hit whose cached
prompt has a different intent is counted as a wrong answer, which lets you pick
the threshold with the best hit rate at an acceptable wrong-answer rate.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from .cache import SemanticCache
from .store import SQLiteStore


def read_log(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


@dataclass
class ReplayResult:
    threshold: float
    requests: int
    hits: int
    wrong_hits: int
    cache: SemanticCache

    @property
    def hit_rate(self) -> float:
        return self.hits / self.requests if self.requests else 0.0

    @property
    def wrong_rate(self) -> float:
        return self.wrong_hits / self.hits if self.hits else 0.0


def replay(records: list[dict], threshold: float, step_seconds: float = 60.0,
           ttl_seconds: float = 24 * 3600, guards: bool = True) -> ReplayResult:
    t = [0.0]
    cache = SemanticCache(SQLiteStore(), threshold=threshold, ttl_seconds=ttl_seconds, guards=guards, clock=lambda: t[0])
    intent_of: dict[tuple[str, str, str], str] = {}
    hits = wrong = 0
    for rec in records:
        t[0] += step_seconds
        tenant, model, prompt = rec["tenant"], rec["model"], rec["prompt"]
        hit = cache.get(tenant, model, prompt)
        if hit:
            hits += 1
            cached_intent = intent_of.get((tenant, model, hit.matched_prompt))
            if "intent" in rec and cached_intent is not None and cached_intent != rec["intent"]:
                wrong += 1
        else:
            cache.put(tenant, model, prompt, rec["response"], int(rec.get("tokens_in", 0)),
                      int(rec.get("tokens_out", 0)))
            if "intent" in rec:
                intent_of[(tenant, model, prompt)] = rec["intent"]
    return ReplayResult(threshold, len(records), hits, wrong, cache)


def sweep(records: list[dict], thresholds: list[float], guards: bool = True) -> list[ReplayResult]:
    return [replay(records, th, guards=guards) for th in thresholds]
