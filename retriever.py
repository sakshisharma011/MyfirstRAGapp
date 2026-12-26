"""RAG steps 3 and 4: index the chunk embeddings, then find those closest to a question.

An embedding is a list of numbers representing the meaning of a text. Texts with
similar meanings get vectors that point in similar directions.
"""

from dataclasses import dataclass

import numpy as np

from chunker import Chunk


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # cosine similarity; higher means closer in meaning


def _normalise(vectors: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embeddings: list[list[float]]):
        if not chunks or len(chunks) != len(embeddings):
            raise ValueError("There must be exactly one embedding per chunk.")
        self.chunks = chunks
        self.vectors = _normalise(np.asarray(embeddings, dtype=np.float32))

    def search(self, question_embedding: list[float], limit: int) -> list[SearchResult]:
        """Return the closest chunks, best first."""
        question = _normalise(np.asarray([question_embedding], dtype=np.float32))[0]
        # For vectors of length 1, the dot product is the cosine similarity.
        scores = self.vectors @ question
        best = np.argsort(-scores, kind="stable")[:limit]
        return [SearchResult(self.chunks[i], float(scores[i])) for i in best]


def filter_by_similarity(results: list[SearchResult], minimum: float) -> list[SearchResult]:
    return [result for result in results if result.score >= minimum]
