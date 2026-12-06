"""Document ingestion/re-indexing/deletion and permission-aware Hybrid RAG endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.auth import RequestContext, get_request_context
from app.rag.schemas import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentIngestRequest,
    DocumentIngestResponse,
    DocumentSummary,
    RagSearchRequest,
    RagSearchResponse,
    ReindexAllRequest,
    ReindexAllResponse,
)
from app.rag.service import RAGService

router = APIRouter(prefix="/api/v1", tags=["rag"])


def get_rag_service(request: Request) -> RAGService:
    svc = getattr(request.app.state, "rag_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG service is not initialized.",
        )
    return svc


@router.get("/documents", response_model=list[DocumentSummary])
async def list_documents(
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> list[DocumentSummary]:
    """List documents visible to the caller's tenant and RBAC role."""
    return await rag.list_documents(ctx)


@router.post(
    "/documents",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
)
async def ingest_document(
    payload: DocumentIngestRequest,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> DocumentIngestResponse:
    """Ingest (or update) a policy document, chunk it, and generate 768d Gemini embeddings."""
    return await rag.ingest_document(ctx, payload)


@router.post("/documents/reindex-all", response_model=ReindexAllResponse)
async def reindex_all_documents(
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
    payload: ReindexAllRequest | None = None,
) -> ReindexAllResponse:
    """Re-chunk and re-embed all (or missing-embedding) RBAC-accessible documents."""
    only_missing = payload.only_missing if payload else False
    return await rag.reindex_all(ctx, only_missing=only_missing)


@router.get("/documents/{doc_key}", response_model=DocumentDetailResponse)
async def get_document(
    doc_key: str,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> DocumentDetailResponse:
    """Inspect a single document and its chunks if permitted by tenant & RBAC role."""
    return await rag.get_document(ctx, doc_key)


@router.post("/documents/{doc_key}/reindex", response_model=DocumentIngestResponse)
async def reindex_document(
    doc_key: str,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> DocumentIngestResponse:
    """Re-chunk and re-embed a single document."""
    return await rag.reindex_document(ctx, doc_key)


@router.delete("/documents/{doc_key}", response_model=DocumentDeleteResponse)
async def delete_document(
    doc_key: str,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> DocumentDeleteResponse:
    """Delete a document and its indexed chunks within the caller's RBAC scope."""
    return await rag.delete_document(ctx, doc_key)


@router.post("/rag/search", response_model=RagSearchResponse)
async def rag_search(
    payload: RagSearchRequest,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    rag: Annotated[RAGService, Depends(get_rag_service)],
) -> RagSearchResponse:
    """Execute pre-filtered SQL Hybrid RAG (pgvector + BM25 + RRF + Reranker) with citations."""
    return await rag.search(ctx, payload)
