"""Pydantic schemas for document management and permission-aware Hybrid RAG."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.auth import AccessLevel


class DocumentIngestRequest(BaseModel):
    doc_key: str = Field(..., min_length=2, max_length=128, pattern=r"^[a-z0-9][a-z0-9\-_]*$")
    title: str = Field(..., min_length=2, max_length=255)
    category: str = Field(default="policy", min_length=2, max_length=64)
    access_level: AccessLevel
    content: str = Field(..., min_length=10)
    source_path: str | None = Field(default=None, max_length=512)
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentSummary(BaseModel):
    id: str
    doc_key: str
    title: str
    category: str
    access_level: AccessLevel
    source_path: str | None = None
    content_hash: str
    chunk_count: int
    embedded_chunk_count: int
    updated_at: datetime


class DocumentChunkView(BaseModel):
    id: str
    chunk_index: int
    section_heading: str | None
    content: str
    token_count: int
    has_embedding: bool
    citation: str


class DocumentDetailResponse(DocumentSummary):
    raw_content: str
    metadata: dict[str, Any]
    chunks: list[DocumentChunkView]


class DocumentIngestResponse(BaseModel):
    document_id: str
    doc_key: str
    access_level: AccessLevel
    chunks_created: int
    chunks_embedded: int
    embedding_model: str
    embedding_dimensions: int
    status: Literal["ingested", "reindexed"]


class ReindexAllRequest(BaseModel):
    only_missing: bool = Field(
        default=False,
        description="If true, only re-embed documents that have chunks missing embeddings.",
    )


class ReindexAllResponse(BaseModel):
    tenant_slug: str
    documents_processed: int
    chunks_embedded: int
    doc_keys: list[str]
    embedding_model: str


class DocumentDeleteResponse(BaseModel):
    deleted: bool
    doc_key: str


SearchMode = Literal["hybrid", "vector", "bm25"]
RerankerOverride = Literal["local_cross_encoder", "gemini_rerank", "none"]


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    candidate_k: int = Field(default=20, ge=5, le=50)
    mode: SearchMode = Field(default="hybrid")
    use_reranker: bool = Field(default=True)
    reranker_provider: RerankerOverride | None = Field(
        default=None,
        description="Optional per-request override for benchmarking rerankers.",
    )
    rrf_k: int = Field(default=60, ge=1, le=200)


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    doc_key: str
    title: str
    category: str
    access_level: AccessLevel
    chunk_index: int
    section_heading: str
    content: str
    citation: str
    vector_rank: int | None = None
    bm25_rank: int | None = None
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float


class RagSearchResponse(BaseModel):
    query: str
    tenant_slug: str
    role: str
    allowed_access_levels: list[str]
    mode: SearchMode
    reranker_used: str
    reranker_model: str
    latency_ms: float
    total_candidates: int
    results: list[RetrievedChunk]
    formatted_context: str
