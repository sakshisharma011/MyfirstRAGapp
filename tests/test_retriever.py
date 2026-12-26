import pytest

from chunker import Chunk
from retriever import SearchResult, VectorIndex, filter_by_similarity

CHUNKS = [Chunk(i, f"text {i}", [1], 0) for i in (1, 2, 3)]


def test_search_orders_by_similarity():
    index = VectorIndex(CHUNKS, [[0, 1], [5, 0], [1, 1]])
    results = index.search([2, 0], limit=2)
    assert [r.chunk.number for r in results] == [2, 3]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.7071, abs=1e-3)


def test_similarity_cutoff_includes_the_limit():
    results = [SearchResult(CHUNKS[0], 0.8), SearchResult(CHUNKS[1], 0.5), SearchResult(CHUNKS[2], 0.49)]
    assert [r.score for r in filter_by_similarity(results, 0.5)] == [0.8, 0.5]


def test_mismatched_embeddings_are_rejected():
    with pytest.raises(ValueError):
        VectorIndex(CHUNKS, [[1, 0]])
