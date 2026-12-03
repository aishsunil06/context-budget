#!/usr/bin/env python3
"""Stage 1: retrieval quality and the token bill, over the full factorial.

Arms: chunk width {128,256,512,1024} x mode {bm25,dense,hybrid} x rerank {off,on}.

What this writes is deliberately not a metric. It stores the ranked chunk list
per query, with each chunk's token count, so every downstream question -- recall
at a fixed k, recall at a fixed token budget, the cost of a rerank -- is
answered from one run instead of needing the factorial re-run per question.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from context_budget import chunking, corpus, encoder, retrieval  # noqa: E402

# 1024 is deliberately absent. The encoder's backbone stops at 512 positions,
# so a 1024-token chunk would be half-read and the arm would measure truncation
# rather than width -- and on two CPU cores it would have cost another ~80
# minutes to measure the wrong thing.
WIDTHS = [128, 256, 512]
MODES = ["bm25", "dense", "hybrid"]
CANDIDATES = 20   # depth handed to the reranker. The union across the three
                  # modes is what actually gets scored, so this is roughly
                  # 35 unique pairs per query per width.
KEEP = 20         # ranked chunks stored per query


def run(out_path: Path, widths, modes, limit=None, max_docs=None, split="test"):
    docs, queries, qrels = corpus.load_split(split)
    if max_docs:
        keep = set(list(docs)[:max_docs]) | {d for q in queries for d in qrels[q.query_id]}
        docs = {k: v for k, v in docs.items() if k in keep}
    if limit:
        queries = queries[:limit]
    embedder = encoder.load_encoder()
    reranker = encoder.load_reranker()

    results, truncation = [], []
    for width in widths:
        t0 = time.time()
        units = chunking.build_index_units(docs, width)
        texts = [u.text for u in units]
        tr = encoder.truncation_for(units, width)
        truncation.append({"width": width, "chunks": len(units),
                           "mean_tokens": tr.mean_tokens,
                           "embedded_fraction": tr.embedded_fraction})
        bm25 = retrieval.BM25(texts)
        dense = retrieval.DenseIndex(texts, embedder)
        print(f"[width {width}] {len(units)} chunks indexed in {time.time()-t0:.0f}s, "
              f"encoder reads {tr.embedded_fraction:.1%} of the mean chunk", flush=True)

        # Candidates for every mode first, so the reranker can be run once over
        # their union. The three modes overlap heavily -- hybrid's candidates are
        # drawn entirely from the other two -- and scoring a (query, chunk) pair
        # twice would be the single largest waste of compute in the study.
        t1 = time.time()
        cands: dict[tuple[str, str], list[int]] = {}
        for q in queries:
            bs = retrieval.top_k(bm25.scores(q.text), CANDIDATES)
            ds = retrieval.top_k(dense.scores(q.text), CANDIDATES)
            cands[(q.query_id, "bm25")] = bs
            cands[(q.query_id, "dense")] = ds
            cands[(q.query_id, "hybrid")] = retrieval.rrf_fuse([bs, ds], CANDIDATES)
        print(f"  candidates for {len(queries)} queries in {time.time()-t1:.0f}s", flush=True)

        pairs = sorted({(qid, i) for (qid, _m), idx in cands.items() for i in idx})
        t2 = time.time()
        qtext = {q.query_id: q.text for q in queries}
        scores = reranker.predict([(qtext[qid], units[i].text) for qid, i in pairs],
                                  batch_size=32, show_progress_bar=False)
        table = {k: float(v) for k, v in zip(pairs, scores)}
        naive = sum(len(v) for v in cands.values())
        print(f"  reranked {len(pairs)} unique pairs (vs {naive} naive) "
              f"in {time.time()-t2:.0f}s", flush=True)

        for mode in modes:
            for q in queries:
                idx = cands[(q.query_id, mode)]
                base = [units[i] for i in idx]
                order = sorted(idx, key=lambda i: -table[(q.query_id, i)])
                results.append({
                    "width": width, "mode": mode, "query_id": q.query_id,
                    "relevant": sorted(qrels[q.query_id]),
                    "rerank_off": [[u.chunk_id, u.doc_id, u.n_tokens] for u in base[:KEEP]],
                    "rerank_on": [[units[i].chunk_id, units[i].doc_id, units[i].n_tokens]
                                  for i in order[:KEEP]]})

        del bm25, dense, units, texts, table

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(
        {"truncation": truncation, "encoder": {"model": encoder.ENCODER,
         "max_tokens": encoder.MAX_TOKENS, "trained_tokens": encoder.TRAINED_TOKENS},
         "candidates": CANDIDATES, "split": split, "queries": len(queries),
         "rows": results}))
    print(f"wrote {len(results)} rows -> {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "stage1.json")
    ap.add_argument("--widths", type=int, nargs="*", default=WIDTHS)
    ap.add_argument("--modes", nargs="*", default=MODES)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-docs", type=int, default=None)
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    a = ap.parse_args()
    run(a.out, a.widths, a.modes, a.limit, a.max_docs, a.split)
