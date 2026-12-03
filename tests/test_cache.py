import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_budget.cache import ExactCache, SemanticCache, replay


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


GOLD = {"a": {"1"}, "b": {"1"}, "c": {"9"}}
VECS = {"a": unit([1, 0]), "b": unit([0.99, 0.14]), "c": unit([0.98, 0.2])}
STREAM = [("a", "qa", VECS["a"]), ("b", "qb", VECS["b"]),
          ("c", "qc", VECS["c"]), ("a", "qa", VECS["a"])]


def answer(_qid, _text, _vec):
    return 100, 0.05


def test_no_cache_never_hits():
    s = replay(STREAM, None, answer, GOLD)
    assert (s.hits, s.false_hits) == (0, 0)
    assert s.tokens_spent == 400


def test_exact_cache_cannot_produce_a_false_hit():
    s = replay(STREAM, ExactCache(), answer, GOLD)
    assert s.hits == 1
    assert s.false_hits == 0


def test_semantic_cache_trades_hits_for_wrong_answers():
    """The point of the study: a hit rate is not a saving if the hit is wrong."""
    loose = replay(STREAM, SemanticCache(0.95), answer, GOLD)
    tight = replay(STREAM, SemanticCache(0.999), answer, GOLD)
    assert loose.hits > tight.hits
    assert loose.false_hits > tight.false_hits


def test_false_hit_requires_disjoint_evidence():
    """'a' and 'b' are different claims sharing gold evidence: not a false hit."""
    s = replay(STREAM[:2], SemanticCache(0.9), answer, GOLD)
    assert s.hits == 1
    assert s.false_hits == 0


def test_savings_are_charged_to_the_hit():
    s = replay(STREAM, ExactCache(), answer, GOLD)
    assert s.tokens_saved == 100
    assert s.tokens_spent == 300
