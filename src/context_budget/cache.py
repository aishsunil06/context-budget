"""Caches in front of retrieval, and the thing their hit rate hides.

An exact cache can only be wrong if the corpus changed. A semantic cache can be
wrong on arrival: it serves a stored answer whenever a new question looks close
enough to an old one, and "close enough" is a threshold somebody picked. The
interesting quantity is therefore not the hit rate but the false-hit rate --
how often a served hit answers a question it was not the answer to.

SciFact makes that measurable without a judge. Two claims that carry disjoint
gold evidence are not the same question, however similar they read, so a cache
hit between them is a wrong answer by construction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Entry:
    """What a cache stores: enough to charge the saving and judge the hit."""
    query_id: str
    tokens: int
    seconds: float


@dataclass
class CacheStats:
    served: int = 0
    hits: int = 0
    false_hits: int = 0
    tokens_spent: int = 0
    tokens_saved: int = 0
    seconds_spent: float = 0.0
    seconds_saved: float = 0.0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.served if self.served else 0.0

    @property
    def false_hit_rate(self) -> float:
        """Share of hits that answered a different question."""
        return self.false_hits / self.hits if self.hits else 0.0

    @property
    def answer_error_rate(self) -> float:
        """Share of all traffic that got a wrong answer because of the cache."""
        return self.false_hits / self.served if self.served else 0.0


class ExactCache:
    """Keyed on the exact query string. Cannot produce a false hit."""

    def __init__(self):
        self.store: dict[str, Entry] = {}

    def lookup(self, text: str, vec=None):
        return self.store.get(text)

    def put(self, text: str, vec, entry) -> None:
        self.store[text] = entry


class SemanticCache:
    """Keyed on embedding proximity, served when cosine >= threshold."""

    def __init__(self, threshold: float):
        self.threshold = threshold
        self.vecs: list[np.ndarray] = []
        self.entries: list[Entry] = []

    def lookup(self, text: str, vec: np.ndarray):
        if not self.entries:
            return None
        sims = np.asarray(self.vecs, dtype=np.float32) @ vec
        best = int(np.argmax(sims))
        return self.entries[best] if float(sims[best]) >= self.threshold else None

    def put(self, text: str, vec: np.ndarray, entry) -> None:
        self.vecs.append(vec)
        self.entries.append(entry)


def replay(stream, cache, answer_fn, gold):
    """Run a query stream through a cache (or None for the no-cache arm).

    A hit is counted false when the stored question's gold evidence is disjoint
    from the incoming question's: the cache then served an answer grounded in
    documents that do not support the claim actually asked about.
    """
    stats = CacheStats()
    for qid, text, vec in stream:
        stats.served += 1
        entry = None if cache is None else cache.lookup(text, vec)
        if entry is not None:
            stats.hits += 1
            stats.tokens_saved += entry.tokens
            stats.seconds_saved += entry.seconds
            if not (gold.get(qid, set()) & gold.get(entry.query_id, set())):
                stats.false_hits += 1
            continue
        tokens, seconds = answer_fn(qid, text, vec)
        stats.tokens_spent += tokens
        stats.seconds_spent += seconds
        if cache is not None:
            cache.put(text, vec, Entry(query_id=qid, tokens=tokens, seconds=seconds))
    return stats
