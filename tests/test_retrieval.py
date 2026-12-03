import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_budget.retrieval import BM25, rrf_fuse, top_k

DOCS = [
    "aspirin reduces the risk of ischemic stroke in adults",
    "metformin is prescribed for type 2 diabetes management",
    "aspirin aspirin aspirin unrelated filler text here",
]


def test_bm25_ranks_the_on_topic_document_first():
    scores = BM25(DOCS).scores("aspirin stroke risk")
    assert top_k(scores, 1)[0] == 0


def test_bm25_saturates_term_frequency():
    """Repeating a term must not beat genuinely matching more query terms."""
    scores = BM25(DOCS).scores("aspirin stroke risk")
    assert scores[0] > scores[2]


def test_unknown_terms_score_zero():
    scores = BM25(DOCS).scores("zzzznotaword")
    assert scores.tolist() == [0.0, 0.0, 0.0]


def test_rrf_prefers_what_both_rankers_agree_on():
    fused = rrf_fuse([[5, 1, 2], [9, 1, 3]], k=3)
    assert fused[0] == 1


def test_top_k_is_sorted_descending():
    import numpy as np
    s = np.array([0.1, 0.9, 0.5, 0.7], dtype=np.float32)
    assert top_k(s, 3) == [1, 3, 2]


def test_top_k_handles_k_larger_than_corpus():
    import numpy as np
    s = np.array([0.1, 0.9], dtype=np.float32)
    assert top_k(s, 10) == [1, 0]
