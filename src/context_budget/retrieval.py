"""The three retrieval modes under test: lexical, dense, and their fusion.

BM25 is implemented here rather than pulled from a package so the ranking is
inspectable and the parameters are pinned in one place: a study comparing
lexical against dense retrieval should not have its lexical arm hidden behind
a dependency's defaults.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class BM25:
    """Okapi BM25 over an in-memory inverted index."""

    def __init__(self, corpus: list[str], k1: float = 0.9, b: float = 0.4):
        self.k1, self.b = k1, b
        self.docs = [tokenize(t) for t in corpus]
        self.lengths = np.array([len(d) for d in self.docs], dtype=np.float32)
        self.avgdl = float(self.lengths.mean()) if len(self.docs) else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, toks in enumerate(self.docs):
            for term, tf in Counter(toks).items():
                self.postings[term].append((i, tf))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.postings.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.docs), dtype=np.float32)
        for term in tokenize(query):
            posting = self.postings.get(term)
            if not posting:
                continue
            idf = self.idf[term]
            for i, tf in posting:
                denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                out[i] += idf * (tf * (self.k1 + 1)) / denom
        return out


class DenseIndex:
    """Cosine similarity over normalized MiniLM embeddings."""

    def __init__(self, corpus: list[str], model, batch_size: int = 256):
        self.model = model
        self.matrix = model.encode(corpus, batch_size=batch_size,
                                   convert_to_numpy=True, normalize_embeddings=True,
                                   show_progress_bar=False).astype(np.float32)

    def scores(self, query: str) -> np.ndarray:
        q = self.model.encode([query], convert_to_numpy=True,
                              normalize_embeddings=True, show_progress_bar=False)
        return (self.matrix @ q[0].astype(np.float32))


def top_k(scores: np.ndarray, k: int) -> list[int]:
    if k >= len(scores):
        order = np.argsort(-scores)
    else:
        part = np.argpartition(-scores, k)[:k]
        order = part[np.argsort(-scores[part])]
    return [int(i) for i in order]


def rrf_fuse(rankings: list[list[int]], k: int, smoothing: int = 60) -> list[int]:
    """Reciprocal rank fusion, the standard hybrid combiner.

    Chosen over a score-weighted blend because BM25 and cosine scores are on
    incomparable scales; fusing on rank avoids inventing a normalization that
    would itself become an unmeasured parameter of the study.
    """
    acc: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            acc[idx] += 1.0 / (smoothing + rank + 1)
    return [i for i, _ in sorted(acc.items(), key=lambda kv: -kv[1])][:k]
