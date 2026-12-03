import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from context_budget import chunking


def test_overlap_is_proportional_not_constant():
    """The width arm must change one thing at a time.

    A constant overlap would leave narrow chunks far more redundant than wide
    ones, so a width comparison would partly measure redundancy. Step size
    must therefore scale with width.
    """
    text = " ".join(f"word{i}" for i in range(2000))
    narrow = chunking.chunk_document("d", text, 128, overlap=0.25)
    wide = chunking.chunk_document("d", text, 512, overlap=0.25)
    assert len(narrow) > len(wide)
    ratio = len(narrow) / len(wide)
    assert 3.0 < ratio < 5.0, ratio


def test_every_token_is_covered():
    text = " ".join(f"word{i}" for i in range(500))
    total = chunking.count_tokens(text)
    chunks = chunking.chunk_document("d", text, 128, overlap=0.0)
    assert sum(c.n_tokens for c in chunks) == total


def test_empty_document_yields_nothing():
    assert chunking.chunk_document("d", "", 128) == []


def test_chunk_never_exceeds_its_width():
    text = " ".join(f"word{i}" for i in range(1000))
    for width in (64, 128, 256):
        assert all(c.n_tokens <= width
                   for c in chunking.chunk_document("d", text, width))
