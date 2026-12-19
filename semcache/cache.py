"""The semantic cache itself."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .embedder import Embedder, HashingEmbedder, normalize
from .guards import veto_reason
from .store import SQLiteStore


@dataclass
class CacheHit:
    response: str
    similarity: float
    matched_prompt: str
    exact: bool


@dataclass
class LLMResult:
    text: str
    tokens_in: int = 0
    tokens_out: int = 0


class SemanticCache:
    """Look up a prompt by meaning before paying for an LLM call.

    threshold: cosine similarity needed for a semantic hit (0-1).
    ttl_seconds: how long an answer stays valid.
    max_entries_per_tenant: LRU limit so one tenant cannot fill the store.
    guards: refuse hits whose numbers, emails, quoted text or negation differ.
    """

    def __init__(self, store: SQLiteStore | None = None, embedder: Embedder | None = None,
                 threshold: float = 0.85, ttl_seconds: float = 24 * 3600,
                 max_entries_per_tenant: int = 10_000, guards: bool = True, clock: Callable[[], float] = time.time) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.store = store or SQLiteStore()
        self.embed = embedder or HashingEmbedder()
        self.threshold = threshold
        self.ttl = ttl_seconds
        self.max_entries = max_entries_per_tenant
        self.guards = guards
        self.clock = clock

    def get(self, tenant: str, model: str, prompt: str) -> CacheHit | None:
        now = self.clock()
        key = normalize(prompt)
        exact = self.store.exact(tenant, model, key, now)
        if exact:
            self.store.touch(exact.id, now)
            self.store.log(now, tenant, model, "hit", 1.0, "exact", exact.tokens_in, exact.tokens_out)
            return CacheHit(exact.response, 1.0, exact.prompt, True)
        entries, matrix = self.store.candidates(tenant, model, now)
        if not entries:
            self.store.log(now, tenant, model, "miss", None, "empty")
            return None
        query = self.embed([prompt])[0]
        sims = matrix @ query
        order = np.argsort(-sims)
        for idx in order[:5]:
            sim = float(sims[idx])
            if sim < self.threshold:
                break
            entry = entries[idx]
            reason = veto_reason(prompt, entry.prompt) if self.guards else None
            if reason:
                self.store.log(now, tenant, model, "vetoed", sim, reason)
                continue
            self.store.touch(entry.id, now)
            self.store.log(now, tenant, model, "hit", sim, "semantic", entry.tokens_in, entry.tokens_out)
            return CacheHit(entry.response, sim, entry.prompt, False)
        best = float(sims[order[0]])
        self.store.log(now, tenant, model, "miss", best, "below threshold" if best < self.threshold else "vetoed")
        return None

    def put(self, tenant: str, model: str, prompt: str, response: str,
            tokens_in: int = 0, tokens_out: int = 0, ttl_seconds: float | None = None) -> None:
        now = self.clock()
        vector = self.embed([prompt])[0]
        self.store.put(tenant, model, prompt, normalize(prompt), response, vector, now,
                       self.ttl if ttl_seconds is None else ttl_seconds, tokens_in, tokens_out)
        if self.store.count(tenant) > self.max_entries:
            self.store.evict(tenant, self.max_entries, now)

    def wrap(self, llm: Callable[[str, str], LLMResult]) -> Callable[[str, str, str], tuple[str, bool]]:
        """Return call(tenant, model, prompt) -> (text, from_cache) that consults the cache first."""

        def call(tenant: str, model: str, prompt: str) -> tuple[str, bool]:
            hit = self.get(tenant, model, prompt)
            if hit:
                return hit.response, True
            result = llm(model, prompt)
            self.put(tenant, model, prompt, result.text, result.tokens_in, result.tokens_out)
            return result.text, False

        return call
