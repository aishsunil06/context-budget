"""Splitting documents into the units a retriever actually indexes.

Chunk width is the first arm of the study, so this has to be measured in real
model tokens rather than words: the token bill a context costs is the thing
being traded against accuracy, and words would misreport it by a varying factor.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    n_tokens: int


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")


def count_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False))


def chunk_document(doc_id: str, text: str, width: int, overlap: float = 0.25) -> list[Chunk]:
    """Fixed-width token chunks with a proportional overlap.

    Overlap is a fraction of width rather than a constant, so the comparison
    across widths changes one thing at a time: a constant overlap would make
    narrow chunks far more redundant than wide ones and confound the arm.
    """
    tok = _tokenizer()
    ids = tok.encode(text, add_special_tokens=False)
    if not ids:
        return []
    step = max(1, int(round(width * (1.0 - overlap))))
    chunks: list[Chunk] = []
    for i in range(0, len(ids), step):
        window = ids[i : i + width]
        if not window:
            break
        chunks.append(Chunk(f"{doc_id}::{len(chunks)}", doc_id,
                            tok.decode(window), len(window)))
        if i + width >= len(ids):
            break
    return chunks


def build_index_units(docs, width: int, overlap: float = 0.25) -> list[Chunk]:
    units: list[Chunk] = []
    for doc in docs.values():
        units.extend(chunk_document(doc.doc_id, doc.full, width, overlap))
    return units
