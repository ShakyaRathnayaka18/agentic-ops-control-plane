"""Permission-aware Hybrid RAG service (pre-filtered SQL pgvector + BM25 + RRF + Reranker)."""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, status

from app.auth import AccessLevel, RequestContext
from app.config import Settings
from app.db import Database
from app.rag.chunking import chunk_markdown, content_sha256
from app.rag.embeddings import EmbeddingClient, EmbeddingConfigurationError, vector_to_pg_literal
from app.rag.reranker import NoOpReranker, RerankCandidate, Reranker, build_reranker
from app.rag.schemas import (
    DocumentChunkView,
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentSummary,
    RagSearchRequest,
    RagSearchResponse,
    ReindexAllResponse,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

# Common English filler words excluded from OR-expanded BM25 websearch queries so
# high-signal domain terms and policy codes dominate lexical scoring.
_STOP_WORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "get",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "our",
        "should",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "us",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)


def format_citation(doc_key: str, section_heading: str | None) -> str:
    """Format an inline citation tag as `[doc_key § section_heading]`."""
    heading = (section_heading or "Overview").strip()
    return f"[{doc_key} § {heading}]"


def build_bm25_websearch_query(query: str) -> str:
    """Convert a natural-language query into an OR-expanded `websearch_to_tsquery` string.

    Preserves exact policy codes (e.g., `POL-14D-STD`, `ERR-DUP-CHG`, `FIN-ABUSE-3X`)
    and numeric thresholds (e.g., `500`, `14`, `45`, `90`) while avoiding PostgreSQL's
    over-restrictive default AND semantics on multi-word user questions.
    """
    raw_tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", query)
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        lower = tok.lower()
        if lower in _STOP_WORDS:
            continue
        if len(lower) < 2 and not lower.isdigit():
            continue
        if lower not in seen:
            seen.add(lower)
            filtered.append(tok)

    if not filtered:
        # Fallback to all alphanumeric tokens if the query was only stop words
        for tok in raw_tokens:
            lower = tok.lower()
            if lower not in seen:
                seen.add(lower)
                filtered.append(tok)

    if not filtered:
        return ""

    # Quote hyphenated policy codes so websearch_to_tsquery treats them as phrase matches
    parts = [f'"{t}"' if "-" in t else t for t in filtered[:24]]
    return " OR ".join(parts)


@dataclass(slots=True)
class _CandidateRow:
    chunk_id: str
    document_id: str
    doc_key: str
    title: str
    category: str
    access_level: str
    chunk_index: int
    section_heading: str
    content: str
    vector_rank: int | None = None
    bm25_rank: int | None = None
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0


def fuse_reciprocal_rank(
    vector_rows: list[dict[str, Any]],
    bm25_rows: list[dict[str, Any]],
    *,
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[_CandidateRow]:
    """Fuse vector and BM25 ranked candidate lists via Reciprocal Rank Fusion (RRF)."""
    merged: dict[str, _CandidateRow] = {}

    for rank, row in enumerate(vector_rows, start=1):
        cid = str(row["chunk_id"])
        cand = _CandidateRow(
            chunk_id=cid,
            document_id=str(row["document_id"]),
            doc_key=str(row["doc_key"]),
            title=str(row["title"]),
            category=str(row["category"]),
            access_level=str(row["access_level"]),
            chunk_index=int(row["chunk_index"]),
            section_heading=str(row["section_heading"] or "Overview"),
            content=str(row["content"]),
            vector_rank=rank,
            vector_score=float(row["score"]),
        )
        merged[cid] = cand

    for rank, row in enumerate(bm25_rows, start=1):
        cid = str(row["chunk_id"])
        if cid in merged:
            cand = merged[cid]
            cand.bm25_rank = rank
            cand.bm25_score = float(row["score"])
        else:
            merged[cid] = _CandidateRow(
                chunk_id=cid,
                document_id=str(row["document_id"]),
                doc_key=str(row["doc_key"]),
                title=str(row["title"]),
                category=str(row["category"]),
                access_level=str(row["access_level"]),
                chunk_index=int(row["chunk_index"]),
                section_heading=str(row["section_heading"] or "Overview"),
                content=str(row["content"]),
                bm25_rank=rank,
                bm25_score=float(row["score"]),
            )

    for cand in merged.values():
        score = 0.0
        if cand.vector_rank is not None:
            score += vector_weight / (rrf_k + cand.vector_rank)
        if cand.bm25_rank is not None:
            score += bm25_weight / (rrf_k + cand.bm25_rank)
        cand.rrf_score = score
        cand.final_score = score

    return sorted(
        merged.values(),
        key=lambda c: (
            c.rrf_score or 0.0,
            c.vector_score if c.vector_score is not None else -1.0,
            c.bm25_score if c.bm25_score is not None else -1.0,
        ),
        reverse=True,
    )


class RAGService:
    """Manages document ingestion, re-indexing, deletion, and RBAC-enforced Hybrid RAG."""

    def __init__(
        self,
        db: Database,
        settings: Settings,
        embedding_client: EmbeddingClient,
        reranker: Reranker | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._embeddings = embedding_client
        self._default_reranker = reranker or build_reranker(settings)
        self._reranker_cache: dict[str, Reranker] = {
            self._default_reranker.provider_name: self._default_reranker
        }

    def _require_pool(self):
        if self._db is None or self._db.pool is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Database connection pool is not initialized.",
            )
        return self._db.pool

    def _get_reranker(self, use_reranker: bool, provider_override: str | None) -> Reranker:
        if not use_reranker:
            return NoOpReranker()
        if provider_override is None:
            return self._default_reranker
        if provider_override not in self._reranker_cache:
            self._reranker_cache[provider_override] = build_reranker(
                self._settings, provider_override=provider_override
            )
        return self._reranker_cache[provider_override]

    async def _resolve_tenant_and_actor(
        self, cur, ctx: RequestContext
    ) -> tuple[str, str | None]:
        """Resolve `tenant_id` and optional `actor_user_id` for audit logging."""
        await cur.execute("SELECT id FROM tenants WHERE slug = %s", (ctx.tenant_slug,))
        tenant_row = await cur.fetchone()
        if tenant_row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Tenant '{ctx.tenant_slug}' not found.",
            )
        tenant_id = str(tenant_row[0])

        await cur.execute(
            "SELECT id FROM users WHERE tenant_id = %s AND email = %s",
            (tenant_id, ctx.user_email),
        )
        user_row = await cur.fetchone()
        actor_user_id = str(user_row[0]) if user_row else None
        return tenant_id, actor_user_id

    async def _write_audit(
        self,
        cur,
        *,
        tenant_id: str,
        actor_user_id: str | None,
        action: str,
        resource_type: str,
        resource_id: str,
        payload: dict[str, Any],
    ) -> None:
        await cur.execute(
            """
            INSERT INTO audit_logs (
                tenant_id, actor_user_id, action, resource_type, resource_id, payload
            )
            VALUES (%s, %s, %s, %s, %s, %s::jsonb)
            """,
            (tenant_id, actor_user_id, action, resource_type, resource_id, json.dumps(payload)),
        )

    def _assert_write_access(self, ctx: RequestContext, access_level: AccessLevel) -> None:
        if access_level.value not in ctx.allowed_access_levels:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Role '{ctx.role.value}' is not permitted to manage documents with "
                    f"access_level '{access_level.value}'."
                ),
            )

    # ------------------------------------------------------------------
    # Document Management (Ingest, List, Get, Re-index, Delete)
    # ------------------------------------------------------------------
    async def ingest_document(
        self,
        ctx: RequestContext,
        req: DocumentIngestRequest,
    ) -> DocumentIngestResponse:
        self._assert_write_access(ctx, req.access_level)
        drafts = chunk_markdown(req.content)
        if not drafts:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Document content produced zero indexable chunks.",
            )

        try:
            vectors = await self._embeddings.embed_documents([d.content for d in drafts])
        except EmbeddingConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc

        pool = self._require_pool()
        doc_hash = content_sha256(req.content)

        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, actor_user_id = await self._resolve_tenant_and_actor(cur, ctx)

            # Prevent a lower-privilege role from overwriting an existing higher-privilege doc
            await cur.execute(
                "SELECT id, access_level FROM documents WHERE tenant_id = %s AND doc_key = %s",
                (tenant_id, req.doc_key),
            )
            existing = await cur.fetchone()
            if existing is not None and existing[1] not in ctx.allowed_access_levels:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Role '{ctx.role.value}' cannot overwrite '{req.doc_key}'.",
                )

            await cur.execute(
                """
                INSERT INTO documents (
                    tenant_id, doc_key, title, category, access_level,
                    source_path, content_hash, raw_content, metadata
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, doc_key) DO UPDATE SET
                    title = EXCLUDED.title,
                    category = EXCLUDED.category,
                    access_level = EXCLUDED.access_level,
                    source_path = EXCLUDED.source_path,
                    content_hash = EXCLUDED.content_hash,
                    raw_content = EXCLUDED.raw_content,
                    metadata = EXCLUDED.metadata,
                    updated_at = NOW()
                RETURNING id
                """,
                (
                    tenant_id,
                    req.doc_key,
                    req.title,
                    req.category,
                    req.access_level.value,
                    req.source_path,
                    doc_hash,
                    req.content,
                    json.dumps(req.metadata),
                ),
            )
            doc_id = str((await cur.fetchone())[0])

            # Replace chunks atomically inside the same transaction
            await cur.execute("DELETE FROM document_chunks WHERE document_id = %s", (doc_id,))

            for draft, vec in zip(drafts, vectors, strict=True):
                await cur.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id, tenant_id, access_level, chunk_index,
                        section_heading, content, token_count, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
                    """,
                    (
                        doc_id,
                        tenant_id,
                        req.access_level.value,
                        draft.chunk_index,
                        draft.section_heading,
                        draft.content,
                        draft.token_count,
                        vector_to_pg_literal(vec),
                        json.dumps({"doc_key": req.doc_key, "title": req.title}),
                    ),
                )

            await self._write_audit(
                cur,
                tenant_id=tenant_id,
                actor_user_id=actor_user_id,
                action="document.ingested",
                resource_type="document",
                resource_id=doc_id,
                payload={
                    "doc_key": req.doc_key,
                    "access_level": req.access_level.value,
                    "chunks_created": len(drafts),
                    "role": ctx.role.value,
                },
            )
            await conn.commit()

        return DocumentIngestResponse(
            document_id=doc_id,
            doc_key=req.doc_key,
            access_level=req.access_level,
            chunks_created=len(drafts),
            chunks_embedded=len(vectors),
            embedding_model=self._embeddings.model_name,
            embedding_dimensions=self._embeddings.dimensions,
            status="ingested",
        )

    async def list_documents(self, ctx: RequestContext) -> list[DocumentSummary]:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, _ = await self._resolve_tenant_and_actor(cur, ctx)
            await cur.execute(
                """
                SELECT
                    d.id,
                    d.doc_key,
                    d.title,
                    d.category,
                    d.access_level,
                    d.source_path,
                    d.content_hash,
                    COUNT(c.id) AS chunk_count,
                    COUNT(c.embedding) AS embedded_chunk_count,
                    d.updated_at
                FROM documents d
                LEFT JOIN document_chunks c ON c.document_id = d.id
                WHERE d.tenant_id = %s
                  AND d.access_level = ANY(%s)
                GROUP BY d.id
                ORDER BY d.doc_key ASC
                """,
                (tenant_id, ctx.allowed_access_levels),
            )
            rows = await cur.fetchall()

        return [
            DocumentSummary(
                id=str(r[0]),
                doc_key=r[1],
                title=r[2],
                category=r[3],
                access_level=AccessLevel(r[4]),
                source_path=r[5],
                content_hash=r[6],
                chunk_count=int(r[7]),
                embedded_chunk_count=int(r[8]),
                updated_at=r[9],
            )
            for r in rows
        ]

    async def get_document(self, ctx: RequestContext, doc_key: str) -> DocumentDetailResponse:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, _ = await self._resolve_tenant_and_actor(cur, ctx)
            await cur.execute(
                """
                SELECT
                    id, doc_key, title, category, access_level, source_path,
                    content_hash, raw_content, metadata, updated_at
                FROM documents
                WHERE tenant_id = %s
                  AND doc_key = %s
                  AND access_level = ANY(%s)
                """,
                (tenant_id, doc_key, ctx.allowed_access_levels),
            )
            doc = await cur.fetchone()
            if doc is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document '{doc_key}' not found in your permitted scope.",
                )

            await cur.execute(
                """
                SELECT id, chunk_index, section_heading, content, token_count,
                       (embedding IS NOT NULL) AS has_embedding
                FROM document_chunks
                WHERE document_id = %s
                  AND tenant_id = %s
                  AND access_level = ANY(%s)
                ORDER BY chunk_index ASC
                """,
                (doc[0], tenant_id, ctx.allowed_access_levels),
            )
            chunk_rows = await cur.fetchall()

        chunks = [
            DocumentChunkView(
                id=str(c[0]),
                chunk_index=int(c[1]),
                section_heading=c[2],
                content=c[3],
                token_count=int(c[4]),
                has_embedding=bool(c[5]),
                citation=format_citation(doc[1], c[2]),
            )
            for c in chunk_rows
        ]
        return DocumentDetailResponse(
            id=str(doc[0]),
            doc_key=doc[1],
            title=doc[2],
            category=doc[3],
            access_level=AccessLevel(doc[4]),
            source_path=doc[5],
            content_hash=doc[6],
            chunk_count=len(chunks),
            embedded_chunk_count=sum(1 for c in chunks if c.has_embedding),
            updated_at=doc[9],
            raw_content=doc[7],
            metadata=doc[8] or {},
            chunks=chunks,
        )

    async def reindex_document(
        self, ctx: RequestContext, doc_key: str
    ) -> DocumentIngestResponse:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, actor_user_id = await self._resolve_tenant_and_actor(cur, ctx)
            await cur.execute(
                """
                SELECT id, title, access_level, raw_content
                FROM documents
                WHERE tenant_id = %s
                  AND doc_key = %s
                  AND access_level = ANY(%s)
                """,
                (tenant_id, doc_key, ctx.allowed_access_levels),
            )
            doc = await cur.fetchone()
            if doc is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document '{doc_key}' not found in your permitted scope.",
                )

            doc_id = str(doc[0])
            title = str(doc[1])
            access_level = AccessLevel(doc[2])
            raw_content = str(doc[3])

        drafts = chunk_markdown(raw_content)
        try:
            vectors = await self._embeddings.embed_documents([d.content for d in drafts])
        except EmbeddingConfigurationError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc

        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("DELETE FROM document_chunks WHERE document_id = %s", (doc_id,))
            for draft, vec in zip(drafts, vectors, strict=True):
                await cur.execute(
                    """
                    INSERT INTO document_chunks (
                        document_id, tenant_id, access_level, chunk_index,
                        section_heading, content, token_count, embedding, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s::jsonb)
                    """,
                    (
                        doc_id,
                        tenant_id,
                        access_level.value,
                        draft.chunk_index,
                        draft.section_heading,
                        draft.content,
                        draft.token_count,
                        vector_to_pg_literal(vec),
                        json.dumps({"doc_key": doc_key, "title": title}),
                    ),
                )
            await cur.execute("UPDATE documents SET updated_at = NOW() WHERE id = %s", (doc_id,))
            await self._write_audit(
                cur,
                tenant_id=tenant_id,
                actor_user_id=actor_user_id,
                action="document.reindexed",
                resource_type="document",
                resource_id=doc_id,
                payload={"doc_key": doc_key, "chunks_embedded": len(vectors)},
            )
            await conn.commit()

        return DocumentIngestResponse(
            document_id=doc_id,
            doc_key=doc_key,
            access_level=access_level,
            chunks_created=len(drafts),
            chunks_embedded=len(vectors),
            embedding_model=self._embeddings.model_name,
            embedding_dimensions=self._embeddings.dimensions,
            status="reindexed",
        )

    async def reindex_all(
        self, ctx: RequestContext, *, only_missing: bool = False
    ) -> ReindexAllResponse:
        docs = await self.list_documents(ctx)
        targets = [
            d
            for d in docs
            if not only_missing or d.embedded_chunk_count < d.chunk_count or d.chunk_count == 0
        ]
        total_embedded = 0
        processed_keys: list[str] = []
        for doc in targets:
            res = await self.reindex_document(ctx, doc.doc_key)
            total_embedded += res.chunks_embedded
            processed_keys.append(doc.doc_key)

        return ReindexAllResponse(
            tenant_slug=ctx.tenant_slug,
            documents_processed=len(processed_keys),
            chunks_embedded=total_embedded,
            doc_keys=processed_keys,
            embedding_model=self._embeddings.model_name,
        )

    async def delete_document(
        self, ctx: RequestContext, doc_key: str
    ) -> DocumentDeleteResponse:
        pool = self._require_pool()
        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, actor_user_id = await self._resolve_tenant_and_actor(cur, ctx)
            await cur.execute(
                """
                DELETE FROM documents
                WHERE tenant_id = %s
                  AND doc_key = %s
                  AND access_level = ANY(%s)
                RETURNING id, access_level
                """,
                (tenant_id, doc_key, ctx.allowed_access_levels),
            )
            deleted = await cur.fetchone()
            if deleted is None:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=f"Document '{doc_key}' not found in your permitted scope.",
                )

            await self._write_audit(
                cur,
                tenant_id=tenant_id,
                actor_user_id=actor_user_id,
                action="document.deleted",
                resource_type="document",
                resource_id=str(deleted[0]),
                payload={"doc_key": doc_key, "access_level": deleted[1], "role": ctx.role.value},
            )
            await conn.commit()

        return DocumentDeleteResponse(deleted=True, doc_key=doc_key)

    # ------------------------------------------------------------------
    # Permission-Aware Hybrid Search (SQL Pre-Filtered Vector + BM25 + RRF + Reranker)
    # ------------------------------------------------------------------
    async def search(self, ctx: RequestContext, req: RagSearchRequest) -> RagSearchResponse:
        started = time.perf_counter()
        pool = self._require_pool()

        query_vec_literal: str | None = None
        if req.mode in ("hybrid", "vector"):
            try:
                query_vec = await self._embeddings.embed_query(req.query)
                query_vec_literal = vector_to_pg_literal(query_vec)
            except EmbeddingConfigurationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
                ) from exc

        bm25_query = build_bm25_websearch_query(req.query) if req.mode in ("hybrid", "bm25") else ""
        vector_rows: list[dict[str, Any]] = []
        bm25_rows: list[dict[str, Any]] = []

        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, _ = await self._resolve_tenant_and_actor(cur, ctx)

            # Vector search (STRICT pre-LLM SQL RBAC filtering before similarity scoring)
            if query_vec_literal is not None:
                # pgvector 0.8+ iterative scan ensures filtered HNSW never under-returns
                await cur.execute("SET LOCAL hnsw.iterative_scan = relaxed_order")
                await cur.execute(
                    """
                    SELECT
                        c.id AS chunk_id,
                        c.document_id,
                        d.doc_key,
                        d.title,
                        d.category,
                        c.access_level,
                        c.chunk_index,
                        c.section_heading,
                        c.content,
                        1.0 - (c.embedding <=> %s::vector) AS cosine_similarity
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.tenant_id = %s
                      AND c.access_level = ANY(%s)
                      AND d.tenant_id = %s
                      AND d.access_level = ANY(%s)
                      AND c.embedding IS NOT NULL
                    ORDER BY c.embedding <=> %s::vector ASC
                    LIMIT %s
                    """,
                    (
                        query_vec_literal,
                        tenant_id,
                        ctx.allowed_access_levels,
                        tenant_id,
                        ctx.allowed_access_levels,
                        query_vec_literal,
                        req.candidate_k,
                    ),
                )
                for row in await cur.fetchall():
                    vector_rows.append(
                        {
                            "chunk_id": row[0],
                            "document_id": row[1],
                            "doc_key": row[2],
                            "title": row[3],
                            "category": row[4],
                            "access_level": row[5],
                            "chunk_index": row[6],
                            "section_heading": row[7],
                            "content": row[8],
                            "score": float(row[9]),
                        }
                    )

            # BM25-style full-text search (STRICT pre-LLM SQL RBAC filtering before ranking)
            if bm25_query:
                await cur.execute(
                    """
                    WITH q AS (
                        SELECT websearch_to_tsquery('english', %s) AS tsq
                    )
                    SELECT
                        c.id AS chunk_id,
                        c.document_id,
                        d.doc_key,
                        d.title,
                        d.category,
                        c.access_level,
                        c.chunk_index,
                        c.section_heading,
                        c.content,
                        ts_rank_cd(c.search_tsv, q.tsq, 32) AS bm25_score
                    FROM document_chunks c
                    JOIN documents d ON d.id = c.document_id
                    CROSS JOIN q
                    WHERE c.tenant_id = %s
                      AND c.access_level = ANY(%s)
                      AND d.tenant_id = %s
                      AND d.access_level = ANY(%s)
                      AND c.search_tsv @@ q.tsq
                    ORDER BY bm25_score DESC
                    LIMIT %s
                    """,
                    (
                        bm25_query,
                        tenant_id,
                        ctx.allowed_access_levels,
                        tenant_id,
                        ctx.allowed_access_levels,
                        req.candidate_k,
                    ),
                )
                for row in await cur.fetchall():
                    bm25_rows.append(
                        {
                            "chunk_id": row[0],
                            "document_id": row[1],
                            "doc_key": row[2],
                            "title": row[3],
                            "category": row[4],
                            "access_level": row[5],
                            "chunk_index": row[6],
                            "section_heading": row[7],
                            "content": row[8],
                            "score": float(row[9]),
                        }
                    )

        # Fuse candidates based on retrieval mode
        if req.mode == "vector":
            candidates = fuse_reciprocal_rank(
                vector_rows, [], rrf_k=req.rrf_k, vector_weight=1.0, bm25_weight=0.0
            )
            for c in candidates:
                c.final_score = c.vector_score if c.vector_score is not None else 0.0
        elif req.mode == "bm25":
            candidates = fuse_reciprocal_rank(
                [], bm25_rows, rrf_k=req.rrf_k, vector_weight=0.0, bm25_weight=1.0
            )
            for c in candidates:
                c.final_score = c.bm25_score if c.bm25_score is not None else 0.0
        else:
            candidates = fuse_reciprocal_rank(vector_rows, bm25_rows, rrf_k=req.rrf_k)

        total_candidates = len(candidates)

        # Optional reranking stage
        reranker = self._get_reranker(req.use_reranker, req.reranker_provider)
        rerank_pool = candidates[: max(req.top_k * 2, 12)]
        reranked_rows: list[_CandidateRow]

        if reranker.provider_name != "none" and rerank_pool:
            rerank_inputs = [
                RerankCandidate(
                    chunk_id=c.chunk_id,
                    doc_key=c.doc_key,
                    section_heading=c.section_heading,
                    content=c.content,
                    base_score=c.final_score,
                )
                for c in rerank_pool
            ]
            rerank_results = await reranker.rerank(req.query, rerank_inputs, top_k=req.top_k)
            by_id = {c.chunk_id: c for c in rerank_pool}
            reranked_rows = []
            for rr in rerank_results:
                cand = by_id.get(rr.chunk_id)
                if cand is not None:
                    cand.rerank_score = rr.rerank_score
                    cand.final_score = rr.rerank_score
                    reranked_rows.append(cand)
        else:
            reranked_rows = candidates[: req.top_k]

        results = [
            RetrievedChunk(
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                doc_key=c.doc_key,
                title=c.title,
                category=c.category,
                access_level=AccessLevel(c.access_level),
                chunk_index=c.chunk_index,
                section_heading=c.section_heading,
                content=c.content,
                citation=format_citation(c.doc_key, c.section_heading),
                vector_rank=c.vector_rank,
                bm25_rank=c.bm25_rank,
                vector_score=round(c.vector_score, 6) if c.vector_score is not None else None,
                bm25_score=round(c.bm25_score, 6) if c.bm25_score is not None else None,
                rrf_score=round(c.rrf_score, 6) if c.rrf_score is not None else None,
                rerank_score=round(c.rerank_score, 6) if c.rerank_score is not None else None,
                final_score=round(c.final_score, 6),
            )
            for c in reranked_rows
        ]

        formatted_context = "\n\n".join(
            f"{r.citation}\n{r.content}" for r in results
        )
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

        return RagSearchResponse(
            query=req.query,
            tenant_slug=ctx.tenant_slug,
            role=ctx.role.value,
            allowed_access_levels=ctx.allowed_access_levels,
            mode=req.mode,
            reranker_used=reranker.provider_name,
            reranker_model=reranker.model_name,
            latency_ms=latency_ms,
            total_candidates=total_candidates,
            results=results,
            formatted_context=formatted_context,
        )
