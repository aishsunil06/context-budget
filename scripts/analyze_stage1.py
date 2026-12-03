#!/usr/bin/env python3
"""Turn the stage 1 run into the two comparisons the project exists to make.

Fixed-k is how retrieval is usually reported and is kept for comparability.
Fixed-budget is the one that answers the question: every arm is allowed the
same number of context tokens, and takes as many of its own top-ranked chunks
as fit. Under that rule a wide chunk is not free -- it spends the budget on
fewer, longer passages -- which is exactly the trade a fixed-k table hides.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from context_budget.metrics import bootstrap_ci, mcnemar, ndcg_at_k, recall_at_k  # noqa: E402

BUDGETS = [512, 1024, 2048, 4096]
FIXED_K = 5


def docs_in_order(chunks):
    """Chunk ranking collapsed to a document ranking, first occurrence wins."""
    seen, out = set(), []
    for _cid, doc_id, _n in chunks:
        if doc_id not in seen:
            seen.add(doc_id)
            out.append(doc_id)
    return out


def take_budget(chunks, budget):
    total, kept = 0, []
    for cid, doc_id, n in chunks:
        if total + n > budget:
            continue
        total += n
        kept.append([cid, doc_id, n])
    return kept, total


def main(path: Path, out: Path):
    payload = json.loads(path.read_text())
    rows = payload["rows"]
    cells = defaultdict(list)
    for r in rows:
        for rk in ("rerank_off", "rerank_on"):
            cells[(r["width"], r["mode"], rk == "rerank_on")].append(
                (r["query_id"], set(r["relevant"]), r[rk]))

    report = {"encoder": payload.get("encoder", {}),
              "truncation": payload.get("truncation", []),
              "candidates": payload.get("candidates"),
              "fixed_k": [], "fixed_budget": [], "rerank_tests": []}

    for (width, mode, rerank), items in sorted(cells.items()):
        rec, nd, toks, hit = [], [], [], []
        for _qid, rel, chunks in items:
            kept = chunks[:FIXED_K]
            ranked = docs_in_order(kept)
            rec.append(recall_at_k(ranked, rel, FIXED_K))
            nd.append(ndcg_at_k(docs_in_order(chunks), rel, 10))
            toks.append(sum(n for _c, _d, n in kept))
            hit.append(bool(set(ranked) & rel))
        m, lo, hi = bootstrap_ci(rec)
        nm, nlo, nhi = bootstrap_ci(nd)
        report["fixed_k"].append({
            "width": width, "mode": mode, "rerank": rerank,
            "recall@5": m, "recall_ci": [lo, hi],
            "ndcg@10": nm, "ndcg_ci": [nlo, nhi],
            "mean_context_tokens": sum(toks) / len(toks),
            "hit_rate": sum(hit) / len(hit)})

        for b in BUDGETS:
            rb, tb, hb = [], [], []
            for _qid, rel, chunks in items:
                kept, total = take_budget(chunks, b)
                ranked = docs_in_order(kept)
                rb.append(recall_at_k(ranked, rel, len(ranked) or 1))
                tb.append(total)
                hb.append(bool(set(ranked) & rel))
            bm, blo, bhi = bootstrap_ci(rb)
            report["fixed_budget"].append({
                "width": width, "mode": mode, "rerank": rerank, "budget": b,
                "recall": bm, "recall_ci": [blo, bhi],
                "mean_tokens_used": sum(tb) / len(tb),
                "hit_rate": sum(hb) / len(hb),
                "mean_chunks": sum(1 for _ in rb) and
                               sum(len(take_budget(c, b)[0]) for _q, _r, c in items) / len(items)})

    # Does reranking pay? Paired, same queries, per (width, mode).
    for width, mode in sorted({(w, m) for w, m, _ in cells}):
        off = {q: bool(set(docs_in_order(c[:FIXED_K])) & r)
               for q, r, c in cells[(width, mode, False)]}
        on = {q: bool(set(docs_in_order(c[:FIXED_K])) & r)
              for q, r, c in cells[(width, mode, True)]}
        keys = sorted(off)
        n01, n10, p = mcnemar([off[k] for k in keys], [on[k] for k in keys])
        report["rerank_tests"].append({
            "width": width, "mode": mode,
            "off_only_wins": n01, "on_only_wins": n10, "p": p,
            "off_hit_rate": sum(off.values()) / len(off),
            "on_hit_rate": sum(on.values()) / len(on)})

    out.write_text(json.dumps(report, indent=2))
    print(f"wrote {out}")
    print(f"\n{'width':>6} {'mode':<7} {'rr':<4} {'recall@5':>9} {'95% CI':<16} {'tokens':>7}")
    for r in report["fixed_k"]:
        ci = f"[{r['recall_ci'][0]:.3f},{r['recall_ci'][1]:.3f}]"
        print(f"{r['width']:>6} {r['mode']:<7} {'on' if r['rerank'] else 'off':<4} "
              f"{r['recall@5']:>9.3f} {ci:<16} {r['mean_context_tokens']:>7.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "results" / "stage1.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "stage1_report.json")
    a = ap.parse_args()
    main(a.inp, a.out)
