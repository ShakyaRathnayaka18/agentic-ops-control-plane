"""Server-side RBAC context and per-request ContextVar for MCP tools.

Tenant and role identity are bound strictly from authenticated HTTP headers
(`X-Tenant-Slug`, `X-User-Email`, `X-User-Role`) via ASGI middleware so that
tool arguments supplied by an LLM can NEVER spoof another tenant or escalate roles.
"""

from __future__ import annotations

from contextvars import ContextVar
from enum import StrEnum

from pydantic import BaseModel, Field


class Role(StrEnum):
    SUPPORT_AGENT = "support_agent"
    SUPPORT_MANAGER = "support_manager"
    FINANCE_ADMIN = "finance_admin"


# Max refund amount (in cents) a role is permitted to approve & settle.
ROLE_MAX_REFUND_APPROVAL_CENTS: dict[Role, int] = {
    Role.SUPPORT_AGENT: 0,           # Cannot settle refunds; may only look up & open tickets
    Role.SUPPORT_MANAGER: 50_000,    # Up to $500.00
    Role.FINANCE_ADMIN: 100_000_000, # Unrestricted (up to $1M safety ceiling)
}


class CallerContext(BaseModel):
    tenant_slug: str = Field(..., min_length=2, max_length=64)
    user_email: str = Field(..., min_length=3, max_length=255)
    role: Role

    @property
    def max_refund_approval_cents(self) -> int:
        return ROLE_MAX_REFUND_APPROVAL_CENTS[self.role]

    def can_settle_refund(self, amount_cents: int) -> bool:
        return amount_cents > 0 and amount_cents <= self.max_refund_approval_cents


_current_caller: ContextVar[CallerContext | None] = ContextVar("mcp_current_caller", default=None)


def set_caller_context(ctx: CallerContext):
    """Bind caller identity for the current async task / HTTP request."""
    return _current_caller.set(ctx)


def reset_caller_context(token) -> None:
    _current_caller.reset(token)


def get_caller_context() -> CallerContext:
    ctx = _current_caller.get()
    if ctx is None:
        raise PermissionError(
            "Missing authenticated caller context. Requests must include "
            "X-MCP-Token, X-Tenant-Slug, X-User-Email, and X-User-Role headers."
        )
    return ctx
