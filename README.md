# Context Budget

**What does each context-assembly decision buy, and what does it cost?**

Retrieval-augmented systems are assembled from a stack of choices — how wide to
chunk, whether to retrieve lexically or by embedding or both, whether to rerank,
whether to cache — and each one is sold as an improvement. They are rarely
priced. This project measures both halves on one corpus and one question set:
what a decision buys in answer quality, and what it costs in context tokens,
latency, and wrong answers.

The headline metric is deliberately not accuracy. It is **accuracy at a fixed
token budget**, because every arm competing for the same context window is the
situation an actual system is in.

## The three stages

| Stage | Question | Cost |
|---|---|---|
| 1. Retrieval | Which assembly reaches the right evidence, and how many tokens does it spend doing it? | Free — scored against human relevance judgments |
| 2. Answers | Does a cheaper context still produce the right answer? | API calls |
| 3. Caching | What does a cache in front of retrieval save, and what does it break? | Free |

## Corpus

[BEIR SciFact](https://github.com/beir-cellar/beir): 5,183 scientific abstracts
and 300 held-out claims with human relevance judgments, plus SUPPORT /
CONTRADICT verdicts. It was chosen for exactly that ground truth — it lets
stages 1 and 3 be scored objectively, with no model in the loop, so only stage 2
costs anything to run.

## Design decisions worth stating

**Correctness is graded against the dataset's labels, not by a model judge.**
The study was designed around an LLM judge validated on hand labels. SciFact
turned out to ship SUPPORT / CONTRADICT verdicts already, so the judge was
dropped: objective ground truth is strictly better, and it keeps the judge's own
error out of every number.

**Chunk overlap is a fraction of width, not a constant.** A constant overlap
leaves narrow chunks far more redundant than wide ones, so a width comparison
would be partly measuring redundancy. The width arm has to change one thing.

**The encoder's truncation is measured, not assumed away.** `all-MiniLM-L6-v2`
ships with `max_seq_length` 256 while its backbone carries 512 position
embeddings. Left at the default, every chunk wider than 256 tokens would be
silently half-embedded and the width arm would be measuring truncation. The
limit is raised to the architectural 512 and the share of each chunk the encoder
actually reads is reported alongside its score.

**Reranking is scored once per (query, chunk) pair, not once per arm.** The
three retrieval modes overlap heavily — hybrid's candidates are drawn entirely
from the other two — so the cross-encoder runs over the union and the arms read
from a shared table. On a two-core CPU this is the difference between hours and
minutes.

**The answer stage carries a no-context control.** An arm comparison cannot
tell "retrieval does not matter" from "the model did not need it". Grading
every claim with no passages at all, under a prompt that asks what the model
already knows, separates the two -- and on this corpus it is what showed the
answer stage could not do its job. It costs about a tenth of the measurement
it validates and belongs before it, not after.

**A cache hit is only a saving if the answer is right.** Semantic caching is
usually reported as a hit rate. Here each hit is also checked against the gold
evidence of the question it was stored for: when the two claims share no
supporting document, the cache answered a different question, and that is
counted as a false hit.

## Results

300 queries, 5,183 abstracts. Brackets are 95% percentile-bootstrap confidence
intervals over queries; the interval is roughly +/- 5 points throughout, so only
gaps wider than that are claimed as real.

### 1. Ranking the arms at fixed k reverses the answer at fixed budget

Compared the usual way -- recall@5, every arm handed the same number of chunks
-- wide chunks look mildly better, and the spread is inside the noise:

| width | best mode | recall@5 |
|---|---|---|
| 128 | hybrid + rerank | 0.761 [0.712, 0.804] |
| 256 | hybrid + rerank | 0.775 [0.726, 0.819] |
| 512 | hybrid | 0.771 [0.724, 0.816] |

Give every arm the same number of *tokens* instead, which is the constraint a
real system is under, and the ordering inverts:

| budget | 128 best | 256 best | 512 best |
|---|---|---|---|
| 512 | **0.718** | 0.681 | 0.597 |
| 1,024 | **0.808** | 0.768 | 0.744 |
| 2,048 | **0.847** | 0.816 | 0.795 |
| 4,096 | 0.851 (2,274 tokens spent) | 0.856 | 0.850 |

At 1,024 tokens the narrowest chunking beats the widest by 6.4 points, and at
512 tokens by 12 points -- both outside the interval. The mechanism is not
subtle: at a 1,024-token budget width 128 fits 8.9 chunks and width 512 fits
3.3, so the wide arm is paying for prose around the evidence. The advantage is
real but it is bounded; by 4,096 tokens every arm has converged on ~0.85, and
width 128 gets there having spent only 2,274 tokens, because it exhausts its
20-candidate pool first. **Narrow chunking does not retrieve better. It wastes
less, and that only matters while the budget is tight.**

### 2. Reranking pays for itself on single-mode retrieval and not on hybrid

Exact paired McNemar over the 300 queries, reranking on versus off, holding
width and mode fixed:

| width | mode | off-only wins | on-only wins | p |
|---|---|---|---|---|
| 128 | bm25 | 6 | 23 | **0.002** |
| 256 | bm25 | 7 | 22 | **0.008** |
| 256 | dense | 5 | 19 | **0.007** |
| 128 | dense | 13 | 24 | 0.099 |
| 256 | hybrid | 11 | 18 | 0.265 |
| 128 | hybrid | 13 | 18 | 0.473 |
| 512 | hybrid | 19 | 14 | 0.487 |
| 512 | bm25 | 12 | 20 | 0.215 |
| 512 | dense | 12 | 15 | 0.701 |

The cross-encoder rescues lexical retrieval reliably. It does nothing
measurable for hybrid retrieval at any width, and at width 512 it is pointed the
wrong way -- 19 queries it broke against 14 it fixed, which is still only noise,
but noise is the whole result. Reciprocal rank fusion appears to be buying the
same correction the reranker does, for the price of a sort.

The costs are not comparable. On two CPU cores, reranking ~10,300 query-chunk
pairs took 799s at width 128, 1,275s at width 256 and 2,102s at width 512 --
the dominant cost of the entire sweep. RRF is free. **If the pipeline already
fuses lexical and dense retrieval, the reranker is the first thing to cut.**

### 3. Semantic caching adds 2.7 points of hit rate over exact matching

A 5,000-request stream drawn Zipf(1.1) from 681 real claims -- repeated traffic,
not synthesized paraphrases:

| cache | hit rate | false-hit rate | tokens saved |
|---|---|---|---|
| none | 0% | -- | 0% |
| exact string match | 86.4% | 0.0% | 87.0% |
| semantic @ 0.80 | 89.1% | 0.09% | 89.6% |
| semantic @ 0.90 | 88.5% | 0.0% | 89.0% |
| semantic @ 0.99 | 87.1% | 0.0% | 87.7% |

Nearly all of the saving is already available from a dictionary lookup. The
embedding model, run on every incoming request, adds 2.7 points. The threshold
-- the parameter these systems are usually tuned on -- moves the hit rate by 2.0
points across its entire plausible range, and false hits never become the
problem they are warned about: 4 in 5,000 requests at the loosest setting,
0 at 0.85 and above.

This is a property of the traffic, and it is the honest caveat on the finding.
Zipfian repetition of a fixed question set is mostly *identical* repeats, which
exact matching already catches; a stream where users ask the same thing in
different words would favour the semantic arm far more. What the measurement
rules out is the assumption that semantic caching is the default and exact
matching the naive baseline. **On repeated traffic, exact matching captures 97%
of the available saving for none of the cost.**

### 4. On this corpus the model already knows the answers, so the answer stage cannot measure retrieval

Six arms from the fixed-budget table, 150 claims each, 900 calls, graded
against SciFact's own verdicts at a 2,048-token context budget:

| arm | accuracy | 95% CI |
|---|---|---|
| 512 hybrid | 0.827 | [0.760, 0.887] |
| 256 hybrid + rerank | 0.827 | [0.760, 0.880] |
| 128 hybrid | 0.820 | [0.760, 0.873] |
| 256 hybrid | 0.813 | [0.747, 0.873] |
| 512 bm25 | 0.807 | [0.740, 0.867] |
| 128 dense + rerank | 0.800 | [0.733, 0.860] |

All fifteen pairwise McNemar tests return p >= 0.39, across arms separated by
12.3 points of budget-normalised recall. A null like that has two explanations
that look identical in the table -- retrieval genuinely does not reach the
answer, or the instrument is flat -- so the question was put to a control:
**grade all 1,109 claims with no passages at all, asking the model only what it
already knows.**

| on the 693 claims SciFact rules decidable | accuracy |
|---|---|
| the model from memory, no passages whatever | **85.4%** |
| always guessing the majority label | 65.8% |

On the 89 decidable claims the arms also saw, the entire pipeline -- 18,944
chunks, hybrid fusion, a cross-encoder reranker, 2,048 tokens of context --
scores 85.4% against **82.0% for handing the model nothing at all.** Head to
head, the best arm rescued 12 claims and broke 9 (p = 0.664). One arm,
128 dense + rerank, finishes *below* the no-passage baseline.

So the answer stage was never measuring retrieval. It was measuring what the
model brought with it. SciFact's claims are drawn from the abstracts of
published papers, and a current model has read that literature; the retrieved
passages are mostly re-confirming a verdict already available from memory.

**This is not a sample-size problem and more claims will not fix it.** The
headroom between 82.0% and 100% is what retrieval could in principle win, and
only ~101 claims in the entire 1,109 are ones where the model commits to an
answer from memory and gets it wrong -- the only claims where evidence has to
do the work. Resolving the effect needs around 250. The corpus does not contain
them.

What this costs the study is stage 2 and nothing else. Stages 1 and 3 are
scored against human judgments and a replay, with no model in the loop, so
findings 1 to 3 stand. What survives from stage 2 is a caution worth more than
the measurement it displaced:

**A RAG pipeline benchmarked on SciFact is substantially benchmarking recall of
the training corpus.** Answer-accuracy numbers on this dataset -- and plausibly
on other BEIR sets built from published literature -- are inflated by prior
knowledge, and a no-context control is the cheapest way to find out by how
much. It cost 1,109 calls and roughly 0.2M tokens here, against 2M for the
measurement it invalidated. Running the control first would have been the
better order.

The fix is a corpus whose questions a model cannot answer unaided -- private
documents, post-cutoff material, or synthetic facts -- not a bigger budget and
not more claims. That is the next version of this study, and it is a different
corpus rather than a parameter change.

### Truncation control

`all-MiniLM-L6-v2` at its shipped `max_seq_length` of 256 would have silently
truncated every width-512 chunk, and the width arm would have measured
truncation. With the limit raised to the backbone's 512, the encoder reads
100.0% of the mean chunk at all three widths (mean chunk length 115, 206 and
317 tokens). The width comparison above is a comparison of chunking.

### What is not measured

- **Whether better retrieval produces better answers.** Stage 2 ran and found
  the corpus unable to answer the question; see finding 4. The measurement
  needs a corpus the model cannot answer from memory.
- **One corpus, one domain.** Scientific abstracts are short and dense. The
  budget effect in finding 1 should weaken on corpora where the evidence is
  spread across long documents.
- **300 queries** is enough to separate 6-point gaps and not enough to separate
  2-point ones. Several arms above are reported as ties for that reason.
- **The candidate pool is capped at 20 chunks**, which is why the 4,096-token
  row converges: the narrow arm runs out of candidates before it runs out of
  budget. The large-budget regime is under-measured.

## Layout

```
src/context_budget/    corpus, chunking, retrieval, reranking, metrics, caching
scripts/stage1_retrieval.py    the factorial sweep
scripts/analyze_stage1.py      fixed-k and fixed-budget reports
scripts/stage2_answers.py      answer accuracy (needs credentials)
scripts/analyze_stage2.py      the gold-split and no-context diagnostics
scripts/stage3_cache.py        the cache replay
tests/                         unit tests for the measurement code
```

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/stage1_retrieval.py
.venv/bin/python scripts/analyze_stage1.py
.venv/bin/python scripts/stage3_cache.py
.venv/bin/python scripts/stage2_answers.py --control --split all  # run first
.venv/bin/python scripts/stage2_answers.py   # needs credentials
.venv/bin/python scripts/analyze_stage2.py
```

Stage 2 is the only stage that costs money. Set `OPENAI_API_KEY`, and pass
`--model` (or set `OPENAI_MODEL`) to choose the grading model. Run
`scripts/stage2_answers.py --dry-run` first: it prints the call count and the
token estimate without sending anything.

The grading model is an instrument, not a variable — it is held fixed across
arms so the only difference between them is the context each was given. Which
model it is does not affect what stage 2 measures, provided it is the same one
throughout.

Download the corpus into `data/` before the first run:

```bash
curl -L -o data/scifact.zip \
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
cd data && unzip scifact.zip
```

## Tests

```bash
.venv/bin/python -m pytest tests/ -q
```
