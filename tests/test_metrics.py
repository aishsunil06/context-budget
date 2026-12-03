import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_budget.metrics import bootstrap_ci, mcnemar, ndcg_at_k, recall_at_k


def test_recall_counts_distinct_relevant_documents():
    assert recall_at_k(["a", "b", "c"], {"a", "d"}, 3) == 0.5
    assert recall_at_k(["a", "a", "a"], {"a", "d"}, 3) == 0.5


def test_ndcg_rewards_rank_not_just_presence():
    first = ndcg_at_k(["gold", "x", "y"], {"gold"}, 10)
    third = ndcg_at_k(["x", "y", "gold"], {"gold"}, 10)
    assert first == 1.0
    assert third < first


def test_mcnemar_ignores_agreements():
    """Only discordant pairs carry information; ties must not shrink the p."""
    a = [True, True, False, False]
    b = [True, True, False, False]
    assert mcnemar(a, b) == (0, 0, 1.0)


def test_mcnemar_detects_a_one_sided_difference():
    a = [True] * 10 + [False] * 10
    b = [False] * 20
    n01, n10, p = mcnemar(a, b)
    assert (n01, n10) == (10, 0)
    assert p < 0.01


def test_bootstrap_interval_brackets_the_mean():
    mean, lo, hi = bootstrap_ci([1.0, 0.0] * 50, seed=1)
    assert lo < mean < hi
    assert abs(mean - 0.5) < 1e-9
