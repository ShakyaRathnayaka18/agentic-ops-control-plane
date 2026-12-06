"""Google Gemini embedding client with MRL 768-dim L2 normalization."""

from __future__ import annotations

import asyncio
import math
from typing import Protocol

from google import genai
from google.genai import types

from app.config import Settings


class EmbeddingConfigurationError(RuntimeError):
    """Raised when embedding generation is requested without a valid API key."""


class EmbeddingClient(Protocol):
    """Protocol for embedding providers (enables deterministic fakes in unit tests)."""

    @property
    def dimensions(self) -> int: ...

    @property
    def model_name(self) -> str: ...

    async def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def embed_query(self, text: str) -> list[float]: ...


def l2_normalize(vector: list[float]) -> list[float]:
    """L2-normalize an embedding vector (recommended for MRL truncated Gemini vectors)."""
    norm = math.sqrt(sum(v * v for v in vector))
    if norm == 0.0:
        return vector
    return [v / norm for v in vector]


def vector_to_pg_literal(vector: list[float]) -> str:
    """Format a Python float list as a PostgreSQL pgvector literal `[v1,v2,...]`."""
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"


class GeminiEmbeddingClient:
    """Async wrapper around `google-genai` `gemini-embedding-001` at 768 dimensions."""

    def __init__(self, settings: Settings, *, batch_size: int = 32) -> None:
        self._api_key = settings.gemini_api_key.strip()
        self._model = settings.gemini_embedding_model
        self._dimensions = settings.embedding_dimensions
        self._batch_size = batch_size
        self._client: genai.Client | None = None

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self) -> genai.Client:
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY is not configured. Set GEMINI_API_KEY in .env to generate embeddings."
            )
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _embed_sync(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        client = self._get_client()
        vectors: list[list[float]] = []
        config = types.EmbedContentConfig(
            output_dimensionality=self._dimensions,
            task_type=task_type,
        )
        for i in range(0, len(texts), self._batch_size):
            batch = texts[i : i + self._batch_size]
            response = client.models.embed_content(
                model=self._model,
                contents=batch,
                config=config,
            )
            if not response.embeddings or len(response.embeddings) != len(batch):
                raise RuntimeError(
                    f"Gemini returned unexpected embedding count for batch of {len(batch)} texts."
                )
            for emb in response.embeddings:
                values = list(emb.values or [])
                if len(values) != self._dimensions:
                    raise RuntimeError(
                        f"Expected {self._dimensions}-dim embedding, got {len(values)}."
                    )
                vectors.append(l2_normalize(values))
        return vectors

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Generate normalized document-chunk embeddings (`RETRIEVAL_DOCUMENT`)."""
        return await asyncio.to_thread(self._embed_sync, texts, "RETRIEVAL_DOCUMENT")

    async def embed_query(self, text: str) -> list[float]:
        """Generate a normalized search-query embedding (`RETRIEVAL_QUERY`)."""
        vectors = await asyncio.to_thread(self._embed_sync, [text], "RETRIEVAL_QUERY")
        return vectors[0]
