"""Healthcheck and RBAC context inspection endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.auth import RequestContext, get_request_context
from app.config import Settings, get_settings

router = APIRouter(tags=["system"])


@router.get("/health")
async def health_check(
    request: Request,
    settings: Annotated[Settings, Depends(get_settings)],
) -> dict:
    db = getattr(request.app.state, "db", None)
    db_status = await db.check_health() if db is not None else {"connected": False}
    overall = "ok" if db_status.get("connected") and db_status.get("pgvector_enabled") else "degraded"
    return {
        "status": overall,
        "service": settings.app_name,
        "version": settings.app_version,
        "llm_provider": "google_gemini",
        "chat_model": settings.gemini_chat_model,
        "embedding_model": settings.gemini_embedding_model,
        "gemini_configured": bool(settings.gemini_api_key),
        "database": db_status,
    }


@router.get("/api/v1/context")
async def inspect_context(
    ctx: Annotated[RequestContext, Depends(get_request_context)],
) -> dict:
    """Return resolved tenant, role, and permitted RAG document access levels."""
    return {
        "tenant_slug": ctx.tenant_slug,
        "user_email": ctx.user_email,
        "role": ctx.role.value,
        "allowed_access_levels": ctx.allowed_access_levels,
        "max_refund_approval_cents": ctx.max_refund_approval_cents,
    }
