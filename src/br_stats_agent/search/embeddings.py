"""Text embeddings through Amazon Bedrock."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import boto3
from botocore.config import Config

if TYPE_CHECKING:
    from mypy_boto3_bedrock_runtime import BedrockRuntimeClient

TITAN_V2 = "amazon.titan-embed-text-v2:0"

# The width of search_document.embedding in schema.sql.
DIMENSIONS = 1024


class Embedder(Protocol):
    model: str

    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class TitanEmbedder:
    """Titan Text Embeddings v2. It takes one text per request, so requests run concurrently."""

    def __init__(
        self, client: BedrockRuntimeClient, model: str = TITAN_V2, *, concurrency: int = 8
    ) -> None:
        self.model = model
        self._client = client
        self._slots = asyncio.Semaphore(concurrency)

    @classmethod
    def for_region(cls, region: str, model: str = TITAN_V2) -> TitanEmbedder:
        # Adaptive retries back off on throttling, which a full index build reaches.
        config = Config(retries={"mode": "adaptive", "max_attempts": 10})
        return cls(boto3.client("bedrock-runtime", region_name=region, config=config), model)

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return list(await asyncio.gather(*(self._embed_one(text) for text in texts)))

    async def _embed_one(self, text: str) -> list[float]:
        async with self._slots:
            return await asyncio.to_thread(self._invoke, text)

    def _invoke(self, text: str) -> list[float]:
        body = json.dumps({"inputText": text, "dimensions": DIMENSIONS, "normalize": True})
        response = self._client.invoke_model(modelId=self.model, body=body)
        embedding: list[float] = json.loads(response["body"].read())["embedding"]
        if len(embedding) != DIMENSIONS:
            raise ValueError(
                f"{self.model} returned {len(embedding)} dimensions; the index holds {DIMENSIONS}"
            )
        return embedding
