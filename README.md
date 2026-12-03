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

**A cache hit is only a saving if the answer is right.** Semantic caching is
usually reported as a hit rate. Here each hit is also checked against the gold
evidence of the question it was stored for: when the two claims share no
supporting document, the cache answered a different question, and that is
counted as a false hit.

## Layout

```
src/context_budget/    corpus, chunking, retrieval, reranking, metrics, caching
scripts/stage1_retrieval.py    the factorial sweep
scripts/analyze_stage1.py      fixed-k and fixed-budget reports
scripts/stage2_answers.py      answer accuracy (needs credentials)
scripts/stage3_cache.py        the cache replay
tests/                         unit tests for the measurement code
```

## Running it

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/stage1_retrieval.py
.venv/bin/python scripts/analyze_stage1.py
.venv/bin/python scripts/stage3_cache.py
```

Stage 2 needs Claude credentials — `ant auth login`, or set `ANTHROPIC_API_KEY`.
Run `scripts/stage2_answers.py --dry-run` first: it prints the call count and
the token estimate without sending anything.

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
