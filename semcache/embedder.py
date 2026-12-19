"""Embedders turn text into unit-length vectors.

The default HashingEmbedder needs no model download: it hashes word unigrams,
word bigrams and character trigrams into a fixed-size vector. It is good at
catching paraphrases that share wording ("reset my password" vs "how do I
reset the password"). For deeper paraphrases plug in any callable that maps a
list of strings to an (n, d) array, e.g. a sentence-transformers model or an
embeddings API.
"""
from __future__ import annotations

import hashlib
import re
from typing import Callable, Sequence

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the to of and or for in on at is are was be i me my we our you your it "
    "do does how can could please would will this that with".split()
)


def normalize(text: str) -> str:
    """Lowercase and collapse whitespace; keeps digits because they change meaning."""
    return " ".join(_WORD.findall(text.lower()))


def _bucket(token: str, dim: int) -> tuple[int, float]:
    h = hashlib.blake2b(token.encode(), digest_size=8).digest()
    n = int.from_bytes(h, "little")
    return n % dim, (1.0 if (n >> 63) & 1 else -1.0)


class HashingEmbedder:
    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim

    def features(self, text: str) -> list[tuple[str, float]]:
        words = normalize(text).split()
        content = [w for w in words if w not in STOPWORDS] or words
        feats: list[tuple[str, float]] = [("w:" + w, 1.0) for w in content]
        feats += [("b:" + a + "_" + b, 0.7) for a, b in zip(content, content[1:])]
        joined = " ".join(content)
        feats += [("c:" + joined[i : i + 3], 0.3) for i in range(max(0, len(joined) - 2))]
        return feats

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok, weight in self.features(text):
                idx, sign = _bucket(tok, self.dim)
                out[row, idx] += sign * weight
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


Embedder = Callable[[Sequence[str]], np.ndarray]
