"""
semantics/embedding_service.py

Pluggable semantic-similarity backend for PB-Drift's drift-scoring
layer. Everything downstream (drift.hop_scorer.HopScorer, and by
extension auditor.drift_auditor.DriftAuditor) depends only on the
abstract SemanticSimilarityService interface defined here -- never on
a concrete backend -- so a production embedding model (e.g. a
sentence-transformers SentenceTransformer) can later be substituted by
implementing this interface and injecting it into HopScorer, with no
change required to HopScorer, DriftAuditor, or any other module.

Semantic similarity, in every implementation of this interface, is a
heuristic signal only. It must never, by itself, be treated as proof
that a delegation hop constitutes an authorization violation -- see
drift.hop_scorer for how it is combined with structural evidence
before any violation category is ever assigned.
"""

from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

from config.settings import get_logger

logger = get_logger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class SemanticSimilarityService(ABC):
    """Abstract contract for turning text into a fixed-length embedding
    and comparing two texts for semantic similarity."""

    @abstractmethod
    def embed(self, text: str) -> tuple[float, ...]:
        """Return a fixed-length vector representation of ``text``."""
        raise NotImplementedError

    @abstractmethod
    def similarity(self, text_a: str, text_b: str) -> float:
        """Return a similarity score in [0.0, 1.0] between two texts,
        where 1.0 means maximally similar under this implementation's
        notion of similarity and 0.0 means no measurable similarity.

        This score is a heuristic signal only. It must never, by
        itself, be treated as proof of an authorization violation.
        """
        raise NotImplementedError


def cosine_similarity(vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
    """Cosine similarity between two equal-length vectors, clamped to
    [0.0, 1.0]. Returns 0.0 (rather than raising) if either vector has
    zero magnitude, since an empty or all-zero embedding (e.g. from an
    empty text) is a legitimate edge case meaning "no measurable
    similarity", not an error condition.
    """

    if len(vector_a) != len(vector_b):
        raise ValueError(f"vector length mismatch: {len(vector_a)} vs {len(vector_b)}")

    dot = sum(a * b for a, b in zip(vector_a, vector_b))
    norm_a = math.sqrt(sum(a * a for a in vector_a))
    norm_b = math.sqrt(sum(b * b for b in vector_b))

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return max(0.0, min(1.0, dot / (norm_a * norm_b)))


class DeterministicLocalEmbeddingService(SemanticSimilarityService):
    """A fully local, dependency-free SemanticSimilarityService using a
    deterministic hashed bag-of-words embedding (the "hashing trick").

    Requires no external API calls, no network access, and no trained
    model weights, making it suitable as PB-Drift's default backend for
    fully reproducible experiments. It is a coarse lexical-overlap
    signal, not a learned semantic model: it correctly recognizes
    strong wording overlap (shared resource/action vocabulary) but
    cannot capture deeper paraphrase-level semantic equivalence the way
    a trained sentence-embedding model can.

    Hashing uses SHA-256 (never Python's randomized built-in ``hash()``)
    so embeddings are stable across processes and runs -- required for
    the reproducibility PB-Drift's experiments depend on.
    """

    def __init__(self, *, dimensions: int = 256) -> None:
        if dimensions <= 0:
            raise ValueError(f"dimensions must be positive, got {dimensions}")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _tokenize(self, text: str) -> list[str]:
        return _TOKEN_PATTERN.findall(text.lower())

    def _hash_token(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
        return int(digest[:16], 16) % self._dimensions

    def embed(self, text: str) -> tuple[float, ...]:
        vector = [0.0] * self._dimensions
        for token in self._tokenize(text):
            vector[self._hash_token(token)] += 1.0

        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0.0:
            vector = [value / norm for value in vector]
        return tuple(vector)

    def similarity(self, text_a: str, text_b: str) -> float:
        if not text_a.strip() or not text_b.strip():
            logger.debug("similarity requested for empty text; returning 0.0")
            return 0.0
        return cosine_similarity(self.embed(text_a), self.embed(text_b))


__all__ = [
    "SemanticSimilarityService",
    "DeterministicLocalEmbeddingService",
    "cosine_similarity",
]