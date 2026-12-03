"""Loading the SciFact corpus, its claims, and the relevance judgments.

SciFact is used because it ships human relevance judgments. That is what makes
stage 1 free: retrieval quality can be scored against ground truth without
asking a language model anything, so only the answer-accuracy stage spends
money.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "scifact"


@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str

    @property
    def full(self) -> str:
        return f"{self.title}\n\n{self.text}".strip()


@dataclass(frozen=True)
class Query:
    query_id: str
    text: str


def load_docs(path: Path | None = None) -> dict[str, Doc]:
    path = path or DATA / "corpus.jsonl"
    out: dict[str, Doc] = {}
    with path.open() as fh:
        for line in fh:
            d = json.loads(line)
            out[d["_id"]] = Doc(d["_id"], d.get("title", ""), d.get("text", ""))
    return out


def load_queries(path: Path | None = None) -> dict[str, Query]:
    path = path or DATA / "queries.jsonl"
    out: dict[str, Query] = {}
    with path.open() as fh:
        for line in fh:
            d = json.loads(line)
            out[d["_id"]] = Query(d["_id"], d["text"])
    return out


def load_qrels(split: str = "test") -> dict[str, set[str]]:
    """query_id -> the set of doc_ids a human marked relevant."""
    rel: dict[str, set[str]] = {}
    with (DATA / "qrels" / f"{split}.tsv").open() as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if int(row["score"]) > 0:
                rel.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return rel


def load_split(split: str = "test") -> tuple[dict[str, Doc], list[Query], dict[str, set[str]]]:
    docs, queries, qrels = load_docs(), load_queries(), load_qrels(split)
    kept = [q for qid, q in queries.items() if qid in qrels]
    kept.sort(key=lambda q: int(q.query_id))
    return docs, kept, qrels
