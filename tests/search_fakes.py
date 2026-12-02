"""A deterministic embedder, so search tests need no Bedrock."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence

from br_stats_agent.search.embeddings import DIMENSIONS
from br_stats_agent.text import normalize


class WordHashEmbedder:
    """Each word sets one dimension, so texts that share words are close."""

    def __init__(self, model: str = "word-hash") -> None:
        self.model = model
        self.calls = 0

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls += len(texts)
        return [self._one(text) for text in texts]

    @staticmethod
    def _one(text: str) -> list[float]:
        vector = [0.0] * DIMENSIONS
        for word in normalize(text).split():
            digest = hashlib.sha256(word.encode()).digest()
            vector[int.from_bytes(digest[:4], "big") % DIMENSIONS] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]
