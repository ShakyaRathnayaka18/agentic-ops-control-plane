"""FastAPI router for LangGraph SSE streaming, agent runs, and HITL approval endpoints."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from app.agent.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    HitlDecisionRequest,
    HitlDecisionResponse,
    PendingApprovalQueueItem,
    RunStateResponse,
)
from app.agent.service import AgentService
from app.auth import RequestContext, get_request_context

router = APIRouter(prefix="/api/v1", tags=["agent"])


def get_agent_service(request: Request) -> AgentService:
    svc = getattr(request.app.state, "agent_service", None)
    if svc is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agent service is not initialized.",
        )
    return svc


@router.post("/agent/stream")
async def stream_agent_run(
    payload: AgentRunRequest,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    agent: Annotated[AgentService, Depends(get_agent_service)],
) -> StreamingResponse:
    """Stream real-time agent events over SSE (guardrails, citations, tools, HITL, tokens, cost)."""
    return StreamingResponse(
        agent.stream_sse(ctx, payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/agent/run", response_model=AgentRunResponse)
async def run_agent(
    payload: AgentRunRequest,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    agent: Annotated[AgentService, Depends(get_agent_service)],
) -> AgentRunResponse:
    """Execute a stateful LangGraph agent run and return the structured JSON response."""
    return await agent.run(ctx, payload)


@router.get("/approvals", response_model=list[PendingApprovalQueueItem])
async def list_pending_approvals(
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    agent: Annotated[AgentService, Depends(get_agent_service)],
) -> list[PendingApprovalQueueItem]:
    """List pending HITL refund approvals scoped to the caller's tenant."""
    return await agent.list_pending_approvals(ctx)


@router.get("/runs/{thread_id}", response_model=RunStateResponse)
async def get_run_state(
    thread_id: str,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    agent: Annotated[AgentService, Depends(get_agent_service)],
) -> RunStateResponse:
    """Inspect a checkpointed LangGraph thread within the caller's tenant."""
    return await agent.get_run_state(ctx, thread_id)


@router.post("/runs/{thread_id}/approve", response_model=HitlDecisionResponse)
async def approve_run(
    thread_id: str,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    agent: Annotated[AgentService, Depends(get_agent_service)],
    payload: HitlDecisionRequest | None = None,
) -> HitlDecisionResponse:
    """Approve a paused HITL refund request (enforcing role caps) and trigger n8n settlement."""
    return await agent.approve_run(ctx, thread_id, payload or HitlDecisionRequest())


@router.post("/runs/{thread_id}/reject", response_model=HitlDecisionResponse)
async def reject_run(
    thread_id: str,
    ctx: Annotated[RequestContext, Depends(get_request_context)],
    agent: Annotated[AgentService, Depends(get_agent_service)],
    payload: HitlDecisionRequest | None = None,
) -> HitlDecisionResponse:
    """Reject a paused HITL refund request and resume the checkpointed workflow cleanly."""
    return await agent.reject_run(ctx, thread_id, payload or HitlDecisionRequest())
