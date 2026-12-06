"""Strict Pydantic v2 input/output schemas for the 4 MCP tools."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class OrderLineItem(BaseModel):
    sku: str
    name: str
    amount_cents: int


class CustomerInfo(BaseModel):
    external_id: str
    name: str
    email: str
    tier: Literal["standard", "pro", "enterprise"]
    lifetime_value_cents: int
    refund_count_90d: int


class LookupOrderInput(BaseModel):
    order_number: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9\-_]+$")


class LookupOrderOutput(BaseModel):
    order_id: str
    tenant_slug: str
    order_number: str
    status: str
    amount_cents: int
    amount_usd: float
    currency: str
    payment_intent_id: str
    items: list[OrderLineItem]
    notes: str | None
    purchased_at: datetime
    days_since_purchase: int
    customer: CustomerInfo


class RefundRequestSummary(BaseModel):
    refund_request_id: str
    amount_cents: int
    status: str
    policy_code: str | None
    reason: str
    approved_by_email: str | None = None
    n8n_execution_id: str | None = None
    created_at: datetime


class CheckPaymentStatusInput(BaseModel):
    order_number: str = Field(..., min_length=3, max_length=64, pattern=r"^[A-Za-z0-9\-_]+$")


class CheckPaymentStatusOutput(BaseModel):
    tenant_slug: str
    order_number: str
    order_status: str
    payment_intent_id: str
    amount_cents: int
    amount_usd: float
    currency: str
    days_since_purchase: int
    within_14d_standard_window: bool
    dispute_active: bool
    refund_blocked_reason: str | None
    customer_tier: str
    customer_refund_count_90d: int
    serial_refund_flag: bool
    internal_risk_code: str | None = None
    existing_refund_requests: list[RefundRequestSummary]


TicketPriority = Literal["P1", "P2", "P3", "P4"]


class CreateSupportTicketInput(BaseModel):
    order_number: str | None = Field(
        default=None, min_length=3, max_length=64, pattern=r"^[A-Za-z0-9\-_]+$"
    )
    customer_external_id: str | None = Field(default=None, min_length=3, max_length=64)
    subject: str = Field(..., min_length=4, max_length=200)
    description: str = Field(..., min_length=8, max_length=4000)
    priority: TicketPriority = Field(default="P3")
    idempotency_key: str = Field(..., min_length=4, max_length=128)


class CreateSupportTicketOutput(BaseModel):
    ticket_id: str
    ticket_number: str
    tenant_slug: str
    order_number: str | None
    customer_external_id: str
    subject: str
    priority: TicketPriority
    status: str
    idempotency_key: str
    idempotent_replay: bool = False
    created_at: str


class TriggerRefundFlowInput(BaseModel):
    refund_request_id: str = Field(..., min_length=8, max_length=64)
    idempotency_key: str = Field(..., min_length=4, max_length=128)


class TriggerRefundFlowOutput(BaseModel):
    refund_request_id: str
    tenant_slug: str
    order_number: str
    amount_cents: int
    amount_usd: float
    currency: str
    status: Literal["settled"]
    n8n_execution_id: str
    payout_reference: str | None = None
    attempts_used: int
    idempotency_key: str
    idempotent_replay: bool = False
    webhook_response: dict[str, Any] = Field(default_factory=dict)
