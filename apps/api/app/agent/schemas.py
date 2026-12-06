"""Pydantic schemas for LangGraph agent runs, SSE events, and HITL approvals."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class AgentRunRequest(BaseModel):
    message: str = Field(..., min_length=2, max_length=4000)
    thread_id: str | None = Field(default=None, min_length=4, max_length=128)
    use_reranker: bool = Field(
        default=False,
        description="Enable LLM/cross-encoder reranking during agent policy retrieval.",
    )
    top_k: int = Field(default=4, ge=1, le=10)


class CitationItem(BaseModel):
    doc_key: str
    title: str
    section_heading: str
    access_level: str
    citation: str
    score: float


class ToolCallTrace(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    is_error: bool
    result: Any
    latency_ms: float


class PendingRefundCard(BaseModel):
    thread_id: str
    refund_request_id: str
    order_number: str
    amount_cents: int
    amount_usd: float
    currency: str = "USD"
    policy_code: str | None = None
    reason: str
    required_role: Literal["support_manager", "finance_admin"]
    idempotency_key: str
    status: str = "pending_approval"


class AgentRunResponse(BaseModel):
    thread_id: str
    tenant_slug: str
    role: str
    status: Literal["completed", "interrupted_hitl", "blocked"]
    answer: str
    pii_redacted: list[str] = Field(default_factory=list)
    guardrail_blocked: bool = False
    citations: list[CitationItem] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    pending_approval: PendingRefundCard | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class HitlDecisionRequest(BaseModel):
    reason: str | None = Field(default=None, max_length=500)


class HitlDecisionResponse(BaseModel):
    thread_id: str
    refund_request_id: str
    order_number: str
    amount_cents: int
    amount_usd: float
    decision: Literal["approved", "rejected"]
    status: Literal["settled", "rejected", "failed"]
    reviewed_by_email: str
    reviewed_by_role: str
    n8n_execution_id: str | None = None
    payout_reference: str | None = None
    answer: str
    settlement_receipt: dict[str, Any] | None = None


class PendingApprovalQueueItem(BaseModel):
    refund_request_id: str
    thread_id: str | None
    order_number: str
    customer_name: str
    customer_tier: str
    amount_cents: int
    amount_usd: float
    currency: str
    policy_code: str | None
    reason: str
    status: str
    requested_by_email: str | None
    required_role: Literal["support_manager", "finance_admin"]
    can_approve_with_current_role: bool
    created_at: datetime


class RunStateResponse(BaseModel):
    thread_id: str
    tenant_slug: str
    status: Literal["completed", "interrupted_hitl", "blocked"]
    answer: str
    pending_approval: PendingRefundCard | None = None
    citations: list[CitationItem] = Field(default_factory=list)
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
