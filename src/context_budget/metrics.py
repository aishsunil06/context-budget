"""Scoring, and the uncertainty around it.

Every headline number in this project is reported with an interval or a
paired test. A point estimate on 300 queries can move several points between
arms for no reason, and the whole question here is whether an arm's gain is
worth its token bill -- which cannot be answered if the gain is noise.
"""
from __future__ import annotations

import math

import numpy as np


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    dcg = sum(1.0 / math.log2(rank + 2)
              for rank, doc in enumerate(retrieved[:k]) if doc in relevant)
    ideal = sum(1.0 / math.log2(rank + 2)
                for rank in range(min(k, len(relevant))))
    return dcg / ideal if ideal else 0.0


def bootstrap_ci(values: list[float], iters: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap interval over queries."""
    arr = np.asarray([v for v in values if not math.isnan(v)], dtype=np.float64)
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(arr, size=(iters, arr.size), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.quantile(draws, alpha / 2)), float(np.quantile(draws, 1 - alpha / 2))


def mcnemar(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact paired test on two binary outcome vectors over the same items.

    Returns (a-only wins, b-only wins, two-sided p). Used instead of comparing
    two accuracy numbers because the arms are run on identical queries, and the
    paired test is what makes "this arm is better" a claim rather than a
    difference of means.
    """
    n01 = sum(1 for x, y in zip(a, b) if x and not y)
    n10 = sum(1 for x, y in zip(a, b) if y and not x)
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    tail = sum(math.comb(n, i) for i in range(min(n01, n10) + 1)) / (2 ** n)
    return n01, n10, min(1.0, 2 * tail)
