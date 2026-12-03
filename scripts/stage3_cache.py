#!/usr/bin/env python3
"""Stage 3: what a cache in front of retrieval saves, and what it breaks.

The query stream is built from the corpus's own claims under a Zipf popularity
law rather than from synthesized paraphrases. Repeats then arise the way they
do in real traffic -- some questions are simply asked more often -- and the
near-misses are genuine distinct claims that happen to read alike, which is the
case a synthesized paraphrase set cannot produce honestly.

Savings are measured, not modelled: the no-cache arm runs real retrieval and
the clock and token counter record what a hit actually avoided.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from context_budget import chunking, corpus, encoder, retrieval  # noqa: E402
from context_budget.cache import ExactCache, SemanticCache, replay  # noqa: E402

THRESHOLDS = [0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99]
WIDTH = 256
TOP_CHUNKS = 5


def build_stream(queries, vecs, n, zipf_s, seed):
    """Sample a request stream: rank-ordered popularity, Zipf weights."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(queries))
    w = 1.0 / np.power(np.arange(1, len(queries) + 1), zipf_s)
    w = w / w.sum()
    picks = rng.choice(order, size=n, replace=True, p=w)
    return [(queries[i].query_id, queries[i].text, vecs[i]) for i in picks]


def main(out_path: Path, n_requests: int, zipf_s: float, seed: int):
    docs = corpus.load_docs()
    all_q = corpus.load_queries()
    gold = {**corpus.load_qrels("train"), **corpus.load_qrels("test")}
    queries = [q for qid, q in sorted(all_q.items(), key=lambda kv: int(kv[0]))
               if qid in gold]
    print(f"{len(docs)} docs, {len(queries)} queries with gold evidence", flush=True)

    embedder = encoder.load_encoder()
    units = chunking.build_index_units(docs, WIDTH)
    print(f"{len(units)} chunks at width {WIDTH}", flush=True)
    index = retrieval.DenseIndex([u.text for u in units], embedder)
    qvecs = embedder.encode([q.text for q in queries], convert_to_numpy=True,
                            normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

    def answer_fn(qid, text, vec):
        """Real retrieval: the work a cache hit avoids."""
        t0 = time.perf_counter()
        idx = retrieval.top_k(index.matrix @ vec, TOP_CHUNKS)
        tokens = sum(units[i].n_tokens for i in idx)
        return tokens, time.perf_counter() - t0

    stream = build_stream(queries, qvecs, n_requests, zipf_s, seed)
    distinct = len({qid for qid, _, _ in stream})
    print(f"stream: {len(stream)} requests over {distinct} distinct queries", flush=True)

    rows = []
    arms = [("none", None), ("exact", ExactCache())]
    arms += [(f"semantic@{t}", SemanticCache(t)) for t in THRESHOLDS]
    for name, cache in arms:
        s = replay(stream, cache, answer_fn, gold)
        saved = s.tokens_saved / (s.tokens_saved + s.tokens_spent) if (s.tokens_saved + s.tokens_spent) else 0.0
        rows.append({"arm": name, "served": s.served, "hits": s.hits,
                     "hit_rate": s.hit_rate, "false_hits": s.false_hits,
                     "false_hit_rate": s.false_hit_rate,
                     "answer_error_rate": s.answer_error_rate,
                     "tokens_spent": s.tokens_spent, "tokens_saved": s.tokens_saved,
                     "token_saving": saved,
                     "seconds_spent": s.seconds_spent, "seconds_saved": s.seconds_saved})
        print(f"{name:<16} hit {s.hit_rate:6.1%}  false-hit {s.false_hit_rate:6.1%}"
              f"  wrong answers {s.answer_error_rate:6.1%}  tokens saved {saved:6.1%}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"config": {"n_requests": n_requests, "zipf_s": zipf_s, "seed": seed,
                    "width": WIDTH, "top_chunks": TOP_CHUNKS,
                    "distinct_queries": distinct}, "arms": rows}, indent=2))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "stage3_cache.json")
    ap.add_argument("--requests", type=int, default=5000)
    ap.add_argument("--zipf", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.requests, a.zipf, a.seed)
