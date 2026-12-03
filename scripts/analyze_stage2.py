#!/usr/bin/env python3
"""Stage 2 diagnostic: why the arms came out indistinguishable.

Stage 2 found no measurable accuracy difference between retrieval arms whose
budget-normalised recall differs by 12 points. That is either a real finding
about context assembly or a flat instrument, and the two look identical in the
accuracy table. This script separates them.

It splits each arm's claims by whether the assembled context actually contained
a gold document, and reports accuracy on each side. If accuracy with no gold
evidence is near chance, retrieval matters and the null is real. If it is high,
the model is answering from prior knowledge or from topically-adjacent
passages, the evidence is doing less work than the design assumed, and the
detectable effect size is correspondingly small.

It then turns that split into the effect size the experiment could have
expected, and the sample size that effect would need.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from context_budget import corpus  # noqa: E402
from context_budget.metrics import bootstrap_ci, mcnemar  # noqa: E402


def control_report(s2, control_path: Path) -> None:
    """What the retrieval pipeline adds over asking the model from memory.

    The control is only interpretable on claims SciFact rules decidable. Its
    prompt pushes the model to commit rather than abstain, so on gold
    NOT_ENOUGH_INFO claims it is wrong close to by construction, and its
    all-claims accuracy is not a number worth reading.
    """
    if not control_path.exists():
        return
    ctl = json.loads(control_path.read_text())["per_query"]["no-context"]
    per_query = s2["per_query"]
    shared = [q for q in next(iter(per_query.values())) if q in ctl]
    dec = [q for q in shared if ctl[q]["gold"] != "NOT_ENOUGH_INFO"]

    corpus_dec = [v for v in ctl.values() if v["gold"] != "NOT_ENOUGH_INFO"]
    acc = sum(v["correct"] for v in corpus_dec) / len(corpus_dec)
    counts: dict[str, int] = {}
    for v in corpus_dec:
        counts[v["gold"]] = counts.get(v["gold"], 0) + 1
    print(f"\nprior knowledge alone, all {len(corpus_dec)} decidable claims "
          f"in the corpus: {acc:.1%}")
    print(f"always guessing the majority label would score "
          f"{max(counts.values())/len(corpus_dec):.1%}")

    print(f"\non the {len(dec)} decidable claims the arms also ran:")
    a = [float(ctl[q]["correct"]) for q in dec]
    m, lo, hi = bootstrap_ci(a)
    print(f"  {'no passages at all':<24} {m:.1%} [{lo:.1%}, {hi:.1%}]")
    best, best_acc = None, -1.0
    for arm, rows in per_query.items():
        b = [float(rows[q]["correct"]) for q in dec]
        m, lo, hi = bootstrap_ci(b)
        print(f"  {arm:<24} {m:.1%} [{lo:.1%}, {hi:.1%}]")
        if m > best_acc:
            best, best_acc = arm, m
    n01, n10, p = mcnemar(a, [float(per_query[best][q]["correct"]) for q in dec])
    print(f"\nbest arm ({best}) against no passages at all: it rescued {n10} "
          f"claims and broke {n01}, p = {p:.3f}")


def assembled_docs(row, key, budget) -> set[str]:
    """The documents a greedy budget fill would actually have shown the model."""
    used, docs = 0, set()
    for _cid, doc, n in row[key]:
        if used + n > budget:
            continue
        used += n
        docs.add(doc)
    return docs


def required_n(delta: float, discordance: float, power_z: float = 0.84) -> int:
    """Paired-McNemar sample size to resolve `delta` at 5% two-sided."""
    if delta <= 0 or discordance <= 0:
        return 0
    return int(((1.96 + power_z) ** 2 * discordance) / delta ** 2) + 1


def main(stage1: Path, stage2: Path, budget: int) -> int:
    s1 = json.loads(stage1.read_text())
    s2 = json.loads(stage2.read_text())
    qrels = corpus.load_qrels("test")
    by = {(r["width"], r["mode"], r["query_id"]): r for r in s1["rows"]}

    print(f"{'arm':<18} {'gold in ctx':>11} {'acc | gold':>11} "
          f"{'acc | none':>11} {'n none':>7}")
    rates, with_gold, without_gold = {}, [], []
    for arm, rows in s2["per_query"].items():
        w, m, rr = arm.split("/")
        key = "rerank_on" if rr == "rr" else "rerank_off"
        hit, miss = [], []
        for qid, v in rows.items():
            gold = set(qrels.get(qid, {}))
            got = assembled_docs(by[(int(w), m, qid)], key, budget)
            (hit if gold & got else miss).append(v["correct"])
        rate = len(hit) / len(rows)
        a_hit = sum(hit) / len(hit) if hit else float("nan")
        a_miss = sum(miss) / len(miss) if miss else float("nan")
        rates[arm] = rate
        with_gold += hit
        without_gold += miss
        print(f"{arm:<18} {rate:>10.1%} {a_hit:>11.1%} {a_miss:>11.1%} "
              f"{len(miss):>7}")

    a_hit = sum(with_gold) / len(with_gold)
    a_miss = sum(without_gold) / len(without_gold)
    worth = a_hit - a_miss
    spread = max(rates.values()) - min(rates.values())
    expected = spread * worth

    # Discordance is what McNemar actually consumes: how often two arms
    # disagree on a claim. Taken from the observed pairwise tests.
    disc = sum(p["a_only"] + p["b_only"] for p in s2["pairwise"])
    disc /= sum(p["n_paired"] for p in s2["pairwise"])

    n_arm = len(next(iter(s2["per_query"].values())))
    print(f"\npooled accuracy with gold evidence        {a_hit:.1%}")
    print(f"pooled accuracy without it                {a_miss:.1%}")
    print(f"so the evidence is worth                  {worth:.1%}")
    print(f"widest gap in gold-in-context rate        {spread:.1%}")
    print(f"=> largest accuracy gap the design can "
          f"produce  {expected:.1%}")
    print(f"\nobserved discordance between arms         {disc:.1%}")
    print(f"claims needed to resolve that gap (80%)   "
          f"{required_n(expected, disc):,}")
    print(f"claims actually available per arm         {n_arm}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", type=Path, default=ROOT / "results" / "stage1.json")
    ap.add_argument("--stage2", type=Path,
                    default=ROOT / "results" / "stage2_answers.json")
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--control", type=Path,
                    default=ROOT / "results" / "stage2_control.json")
    a = ap.parse_args()
    rc = main(a.stage1, a.stage2, a.budget)
    control_report(json.loads(a.stage2.read_text()), a.control)
    raise SystemExit(rc)
