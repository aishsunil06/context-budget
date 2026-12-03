#!/usr/bin/env python3
"""Stage 2: does a cheaper context still answer the question correctly?

Stages 1 and 3 measure retrieval and caching without a model. This stage is
the one that costs money, so it is kept small and deliberately shaped:

* Correctness is graded against SciFact's own SUPPORT / CONTRADICT labels, not
  by a model judge. The approved design called for an LLM judge validated
  against hand labels; the dataset turned out to carry the labels already, so
  the judge was dropped. Objective ground truth beats a validated judge, and it
  removes the judge's own error from every number below.
* Only a handful of arms from stage 1 are run, chosen to span the range rather
  than to flatter it, and each arm sees an identical token budget.
* Arms are compared with a paired exact McNemar test over the same claims.

The model is an instrument here, not a variable: it is held fixed across arms
so that the only thing differing between them is the context they were given.
Any competent instruction-following model serves. Pass --model to change it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from context_budget import corpus  # noqa: E402
from context_budget.metrics import bootstrap_ci, mcnemar  # noqa: E402

DEFAULT_MODEL = "gpt-5.4-mini"
BUDGET = 2048
LABELS = ["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]

SYSTEM = (
    "You decide whether a scientific claim is supported by the passages given.\n"
    "Answer SUPPORT if the passages state or clearly imply the claim is true, "
    "CONTRADICT if they state or clearly imply it is false, and "
    "NOT_ENOUGH_INFO if the passages do not settle it.\n"
    "Judge only from the passages. Do not use outside knowledge."
)

SCHEMA = {
    "type": "json_schema",
    "name": "verdict",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": LABELS},
            "cited_passage": {"type": "integer",
                              "description": "1-based index of the passage that decided it, or 0 for none"},
        },
        "required": ["label", "cited_passage"],
        "additionalProperties": False,
    },
}


CONTROL_ARM = ("none", "none", False)

# The arms' system prompt forbids outside knowledge, which is right for them
# and useless for the control: with no passages, a model that obeys it answers
# NOT_ENOUGH_INFO every time and the control measures instruction-following
# rather than difficulty. The control therefore asks the opposite question --
# what does the model already know? -- so that "the retrieval had nothing to
# add here" and "the model could not have known this" are separable.
CONTROL_SYSTEM = (
    "You decide whether a scientific claim is true, using only what you "
    "already know. No passages are provided.\n"
    "Answer SUPPORT if the claim is true, CONTRADICT if it is false, and "
    "NOT_ENOUGH_INFO only if you genuinely cannot tell.\n"
    "Commit to SUPPORT or CONTRADICT whenever you have a view."
)


def arm_key(arm) -> str:
    if arm == CONTROL_ARM:
        return "no-context"
    width, mode, rerank = arm
    return f"{width}/{mode}/{'rr' if rerank else 'base'}"


def gold_labels() -> dict[str, str]:
    """SciFact stores the verdict per supporting document in query metadata."""
    out: dict[str, str] = {}
    with (corpus.DATA / "queries.jsonl").open() as fh:
        for line in fh:
            d = json.loads(line)
            labels = {e["label"] for ev in (d.get("metadata") or {}).values()
                      for e in ev}
            if labels == {"SUPPORT"}:
                out[d["_id"]] = "SUPPORT"
            elif labels == {"CONTRADICT"}:
                out[d["_id"]] = "CONTRADICT"
            elif not labels:
                out[d["_id"]] = "NOT_ENOUGH_INFO"
    return out


def assemble(chunks, chunk_text, budget):
    used, passages = 0, []
    for cid, _doc, n in chunks:
        if used + n > budget:
            continue
        used += n
        passages.append((cid, chunk_text[cid]))
    return passages, used


def pick_arms(report, budget: int = BUDGET) -> list[tuple[int, str, bool]]:
    """Six arms chosen to carry stage 1's two findings into answer accuracy.

    Stage 1 found (a) that narrow chunking leads by several points once the
    comparison is budget-normalised, and (b) that reranking is significant on
    single-mode retrieval and not measurable on hybrid. An arm set that does not
    vary width, or that varies rerank only off hybrid, cannot test either. So
    the arms are picked from the fixed-budget table at this stage's own budget:

    * the best and worst arms at that budget, which bound the range;
    * hybrid at all three widths with rerank off, the width contrast at matched
      mode -- this is the one that decides whether finding (a) survives;
    * hybrid at 256 with rerank on, paired against its off twin, which is where
      stage 1 measured the reranker buying nothing.
    """
    rows = [r for r in report["fixed_budget"] if r["budget"] == budget]
    rows.sort(key=lambda r: -r["recall"])
    key = lambda r: (r["width"], r["mode"], r["rerank"])  # noqa: E731

    chosen = [key(rows[0]), key(rows[-1])]
    for width in (128, 256, 512):
        chosen.append((width, "hybrid", False))
    chosen.append((256, "hybrid", True))

    out = []
    for arm in chosen:                      # dedupe, keep order
        if arm not in out:
            out.append(arm)
    return out


def main(stage1: Path, report_path: Path, out: Path, limit: int, dry_run: bool,
         model: str, workers: int, split: str = "test", budget: int = BUDGET,
         control: bool = False, only: Path | None = None):
    payload = json.loads(stage1.read_text())
    report = json.loads(report_path.read_text())
    gold = gold_labels()

    by_cell = defaultdict(dict)
    for r in payload["rows"]:
        by_cell[(r["width"], r["mode"])][r["query_id"]] = r

    queries = {q.query_id: q for q in corpus.load_split(split)[1]}
    qids = [q for q in sorted(queries, key=int) if q in gold]
    if only:
        keep = set(json.loads(only.read_text()))
        qids = [q for q in qids if q in keep]
    qids = qids[:limit] if limit else qids

    # The control is the no-evidence baseline. It grades each claim with no
    # passages at all, which is what makes a claim's difficulty measurable
    # independently of any retrieval arm -- and so what lets a later run be
    # restricted to the claims where retrieval has anything to contribute.
    arms = [CONTROL_ARM] if control else pick_arms(report, budget)
    if control:
        print(f"control: {len(qids)} claims graded with no passages")
    else:
        print(f"{len(arms)} arms x {len(qids)} claims = {len(arms)*len(qids)} "
              f"calls at a {budget}-token context budget")
        for w, m, rr in arms:
            print(f"   width {w:>4}  {m:<7} rerank {'on' if rr else 'off'}")
    per_call = 200 if control else budget + 200
    if dry_run:
        print(f"\ndry run: nothing sent. Estimated input "
              f"~{len(arms)*len(qids)*per_call/1e6:.2f}M tokens on {model}.")
        return 0

    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set; nothing was sent.", file=sys.stderr)
        return 2

    from openai import OpenAI

    # Chunk text is rebuilt rather than stored: stage 1 keeps ids and token
    # counts only, so the artifact stays small enough to commit.
    text_by_width = {}
    if not control:
        from context_budget import chunking
        docs = corpus.load_docs()
        for width in {w for w, _m, _rr in arms}:
            text_by_width[width] = {c.chunk_id: c.text
                                    for c in chunking.build_index_units(docs, width)}

    # The calls are independent, so they go out concurrently. Ordering is not
    # a concern: every result is written under its own (arm, query) key.
    client = OpenAI(max_retries=5)

    def grade(arm, qid):
        if arm == CONTROL_ARM:
            used = 0
            prompt = f"Claim: {queries[qid].text}"
        else:
            width, mode, rerank = arm
            row = by_cell[(width, mode)][qid]
            passages, used = assemble(
                row["rerank_on" if rerank else "rerank_off"],
                text_by_width[width], budget)
            body = "\n\n".join(f"[{i+1}] {t}"
                                for i, (_c, t) in enumerate(passages))
            prompt = f"Passages:\n{body}\n\nClaim: {queries[qid].text}"
        msg = client.responses.create(
            model=model,
            instructions=CONTROL_SYSTEM if arm == CONTROL_ARM else SYSTEM,
            input=prompt,
            max_output_tokens=2048,
            reasoning={"effort": "low"},
            text={"format": SCHEMA},
        )
        parsed = json.loads(msg.output_text)
        return {
            "predicted": parsed["label"], "gold": gold[qid],
            "correct": parsed["label"] == gold[qid],
            "context_tokens": used,
            "input_tokens": msg.usage.input_tokens,
            "output_tokens": msg.usage.output_tokens,
        }

    tasks = [(arm, qid) for arm in arms for qid in qids]
    results = defaultdict(dict)
    failures = []
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(grade, arm, qid): (arm, qid) for arm, qid in tasks}
        for fut in as_completed(futures):
            arm, qid = futures[fut]
            done += 1
            try:
                results[arm_key(arm)][qid] = fut.result()
            except Exception as exc:                      # noqa: BLE001
                failures.append({"arm": arm_key(arm), "query_id": qid,
                                 "error": f"{type(exc).__name__}: {exc}"})
            if done % 50 == 0 or done == len(tasks):
                print(f"  {done}/{len(tasks)} calls, {len(failures)} failed",
                      flush=True)

    if failures:
        print(f"\n{len(failures)} calls failed and are excluded from every "
              f"number below; see 'failures' in the output file.", file=sys.stderr)

    for arm in arms:
        key = arm_key(arm)
        rows = results[key]
        if not rows:
            continue
        acc = sum(v["correct"] for v in rows.values()) / len(rows)
        toks = sum(v["input_tokens"] for v in rows.values())
        print(f"{key:<22} n {len(rows):>3}  accuracy {acc:6.1%}  "
              f"input tokens {toks:,}  per correct answer "
              f"{toks/max(1, acc*len(rows)):,.0f}", flush=True)

    summary = []
    for key, rows in results.items():
        acc = [float(v["correct"]) for v in rows.values()]
        m, lo, hi = bootstrap_ci(acc)
        toks = sum(v["input_tokens"] for v in rows.values())
        summary.append({"arm": key, "accuracy": m, "accuracy_ci": [lo, hi],
                        "input_tokens": toks,
                        "tokens_per_correct": toks / max(1, sum(acc))})
    pairs = []
    keys = list(results)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            both = [q for q in qids if q in results[a] and q in results[b]]
            va = [results[a][q]["correct"] for q in both]
            vb = [results[b][q]["correct"] for q in both]
            n01, n10, p = mcnemar(va, vb)
            pairs.append({"a": a, "b": b, "n_paired": len(both),
                          "a_only": n01, "b_only": n10, "p": p})

    out.write_text(json.dumps({"model": model, "budget": budget,
                               "split": split, "control": control,
                               "requested_per_arm": len(qids),
                               "failures": failures,
                               "summary": summary, "pairwise": pairs,
                               "per_query": results}, indent=2))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", type=Path, default=ROOT / "results" / "stage1.json")
    ap.add_argument("--report", type=Path, default=ROOT / "results" / "stage1_report.json")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "stage2_answers.json")
    ap.add_argument("--limit", type=int, default=None,
                    help="cap claims per arm (default: every labelled claim)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL", DEFAULT_MODEL),
                    help=f"grading model (default {DEFAULT_MODEL}, or $OPENAI_MODEL)")
    ap.add_argument("--workers", type=int, default=8,
                    help="concurrent requests (default 8)")
    ap.add_argument("--split", default="test", choices=["test", "train", "all"])
    ap.add_argument("--budget", type=int, default=BUDGET)
    ap.add_argument("--control", action="store_true",
                    help="grade every claim with no passages at all")
    ap.add_argument("--only", type=Path, default=None,
                    help="JSON list of query_ids to restrict the run to")
    a = ap.parse_args()
    raise SystemExit(main(a.stage1, a.report, a.out, a.limit, a.dry_run, a.model,
                          a.workers, a.split, a.budget, a.control, a.only))
