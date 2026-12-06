"""Pluggable reranker supporting local cross-encoders (BGE-Reranker), Gemini, or no-op."""

from __future__ import annotations

import asyncio
import json
import logging
import math
from dataclasses import dataclass
from typing import Any, Protocol

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.config import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    chunk_id: str
    doc_key: str
    section_heading: str
    content: str
    base_score: float


@dataclass(frozen=True, slots=True)
class RerankResult:
    chunk_id: str
    rerank_score: float


class Reranker(Protocol):
    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    async def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        top_k: int,
    ) -> list[RerankResult]: ...


class NoOpReranker:
    """Pass-through reranker that preserves fused retrieval order."""

    @property
    def provider_name(self) -> str:
        return "none"

    @property
    def model_name(self) -> str:
        return "none"

    async def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        top_k: int,
    ) -> list[RerankResult]:
        return [
            RerankResult(chunk_id=c.chunk_id, rerank_score=c.base_score)
            for c in candidates[:top_k]
        ]


class _GeminiScoreItem(BaseModel):
    index: int = Field(..., ge=0)
    score: float = Field(..., ge=0.0, le=1.0)


class _GeminiRerankPayload(BaseModel):
    scores: list[_GeminiScoreItem]


class GeminiReranker:
    """Listwise relevance reranker backed by Google Gemini structured JSON output."""

    def __init__(self, api_key: str, model: str = "gemini-3.5-flash-lite") -> None:
        self._api_key = api_key.strip()
        self._model = model
        self._client: genai.Client | None = None

    @property
    def provider_name(self) -> str:
        return "gemini_rerank"

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self) -> genai.Client:
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _rerank_sync(
        self,
        query: str,
        candidates: list[RerankCandidate],
        top_k: int,
    ) -> list[RerankResult]:
        if not candidates:
            return []
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            logger.warning("GEMINI_API_KEY missing for GeminiReranker; keeping RRF order.")
            return [
                RerankResult(chunk_id=c.chunk_id, rerank_score=c.base_score)
                for c in candidates[:top_k]
            ]

        passages = "\n\n".join(
            f"[{i}] ({c.doc_key} § {c.section_heading})\n{c.content}"
            for i, c in enumerate(candidates)
        )
        prompt = (
            "You are a strict retrieval relevance reranker for enterprise customer support "
            "and billing policies.\n"
            "Score each candidate passage from 0.0 (irrelevant) to 1.0 (directly answers "
            "the query or specifies the exact policy rule, code, threshold, or exception).\n"
            "Be precise: distinguish exact policy codes, dollar thresholds, role authorities, "
            "and edge-case rules.\n\n"
            f"Query: {query}\n\n"
            f"Candidates:\n{passages}"
        )

        try:
            client = self._get_client()
            resp = client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=_GeminiRerankPayload,
                ),
            )
            raw_text = (resp.text or "").strip()
            parsed = _GeminiRerankPayload.model_validate(json.loads(raw_text))
            score_by_idx = {item.index: float(item.score) for item in parsed.scores}
        except Exception as exc:  # noqa: BLE001
            logger.warning("GeminiReranker failed (%s); falling back to base RRF order.", exc)
            return [
                RerankResult(chunk_id=c.chunk_id, rerank_score=c.base_score)
                for c in candidates[:top_k]
            ]

        ranked = sorted(
            enumerate(candidates),
            key=lambda pair: (score_by_idx.get(pair[0], 0.0), pair[1].base_score),
            reverse=True,
        )
        return [
            RerankResult(chunk_id=cand.chunk_id, rerank_score=score_by_idx.get(idx, 0.0))
            for idx, cand in ranked[:top_k]
        ]

    async def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        top_k: int,
    ) -> list[RerankResult]:
        return await asyncio.to_thread(self._rerank_sync, query, candidates, top_k)


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class LocalCrossEncoderReranker:
    """Local cross-encoder reranker (supports `fastembed` ONNX or `sentence-transformers`)."""

    def __init__(self, model_name: str = "BAAI/bge-reranker-base") -> None:
        self._model_name = model_name
        self._backend: str | None = None
        self._model: Any = None

    @property
    def provider_name(self) -> str:
        return "local_cross_encoder"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder  # type: ignore[import-not-found]

            self._model = TextCrossEncoder(model_name=self._model_name)
            self._backend = "fastembed"
            logger.info("Loaded fastembed cross-encoder: %s", self._model_name)
            return
        except ImportError:
            pass

        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

            self._model = CrossEncoder(self._model_name)
            self._backend = "sentence_transformers"
            logger.info("Loaded sentence-transformers cross-encoder: %s", self._model_name)
            return
        except ImportError as exc:
            raise ImportError(
                "LocalCrossEncoderReranker requires `fastembed` or `sentence-transformers`."
            ) from exc

    def _rerank_sync(
        self,
        query: str,
        candidates: list[RerankCandidate],
        top_k: int,
    ) -> list[RerankResult]:
        if not candidates:
            return []
        self._ensure_loaded()
        docs = [f"{c.section_heading}\n{c.content}" for c in candidates]

        if self._backend == "fastembed":
            raw_scores = [float(s) for s in self._model.rerank(query, docs)]
        else:
            pairs = [(query, d) for d in docs]
            raw_scores = [float(s) for s in self._model.predict(pairs)]

        # Normalize logits to (0, 1) if outside standard probability range
        scores = [_sigmoid(s) if (s < 0.0 or s > 1.0) else s for s in raw_scores]

        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda pair: (pair[1], pair[0].base_score),
            reverse=True,
        )
        return [
            RerankResult(chunk_id=cand.chunk_id, rerank_score=score)
            for cand, score in ranked[:top_k]
        ]

    async def rerank(
        self,
        query: str,
        candidates: list[RerankCandidate],
        top_k: int,
    ) -> list[RerankResult]:
        return await asyncio.to_thread(self._rerank_sync, query, candidates, top_k)


def is_local_cross_encoder_available() -> bool:
    """Check whether either `fastembed` or `sentence-transformers` is importable."""
    try:
        import fastembed.rerank.cross_encoder  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        pass
    try:
        import sentence_transformers  # type: ignore[import-not-found]  # noqa: F401

        return True
    except ImportError:
        return False


def build_reranker(settings: Settings, provider_override: str | None = None) -> Reranker:
    """Instantiate the configured reranker with safe fallback if local ML deps are absent."""
    provider = provider_override or settings.reranker_provider

    if provider == "none":
        return NoOpReranker()

    if provider == "local_cross_encoder":
        if is_local_cross_encoder_available():
            return LocalCrossEncoderReranker(model_name=settings.reranker_model)
        if settings.gemini_api_key and settings.gemini_api_key != "your_gemini_api_key_here":
            logger.warning(
                "local_cross_encoder requested, but neither `fastembed` nor "
                "`sentence-transformers` is installed; falling back to `gemini_rerank`."
            )
            return GeminiReranker(
                api_key=settings.gemini_api_key,
                model=settings.gemini_chat_model,
            )
        logger.warning(
            "local_cross_encoder requested, but no local runtime or GEMINI_API_KEY found; "
            "falling back to NoOpReranker."
        )
        return NoOpReranker()

    if provider == "gemini_rerank":
        return GeminiReranker(
            api_key=settings.gemini_api_key,
            model=settings.gemini_chat_model,
        )

    return NoOpReranker()
