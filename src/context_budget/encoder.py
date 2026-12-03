"""One place that decides how text becomes a vector, and admits what it drops.

all-MiniLM-L6-v2 ships with max_seq_length 256 while its BERT backbone carries
512 position embeddings. Left at the default, every chunk wider than 256 tokens
would be silently half-embedded and the chunk-width arm would be measuring
truncation rather than width. The limit is therefore raised to the
architectural 512 and stated, and the 1024-token arm is kept deliberately as
the case that exceeds even that -- with the share of each chunk the encoder
actually reads reported alongside its score, so a wide-chunk result can never
be read as if the encoder had seen the whole chunk.
"""
from __future__ import annotations

from dataclasses import dataclass

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_TOKENS = 512          # the backbone's limit, not the shipped default of 256
TRAINED_TOKENS = 256      # what the model was actually trained at


@dataclass(frozen=True)
class Truncation:
    width: int
    mean_tokens: float
    mean_embedded: float

    @property
    def embedded_fraction(self) -> float:
        return self.mean_embedded / self.mean_tokens if self.mean_tokens else 1.0


def load_encoder():
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(ENCODER)
    model.max_seq_length = MAX_TOKENS
    return model


def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER, max_length=MAX_TOKENS)


def truncation_for(chunks, width: int) -> Truncation:
    """How much of each chunk the encoder will actually read."""
    if not chunks:
        return Truncation(width, 0.0, 0.0)
    n = [c.n_tokens for c in chunks]
    return Truncation(width, sum(n) / len(n),
                      sum(min(t, MAX_TOKENS) for t in n) / len(n))
