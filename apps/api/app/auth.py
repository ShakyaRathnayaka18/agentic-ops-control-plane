"""Multi-tenant RBAC definitions and request context extraction.

Access levels are strictly enforced at the SQL query boundary BEFORE any
retrieved chunks are passed to the LLM, preventing cross-tenant and
cross-role prompt leakage.
"""

from __future__ import annotations

from enum import StrEnum

from fastapi import Header, HTTPException, status
from pydantic import BaseModel, Field


class Role(StrEnum):
    SUPPORT_AGENT = "support_agent"
    SUPPORT_MANAGER = "support_manager"
    FINANCE_ADMIN = "finance_admin"


class AccessLevel(StrEnum):
    PUBLIC = "public"
    SUPPORT = "support"
    MANAGER_ONLY = "manager_only"
    FINANCE_INTERNAL = "finance_internal"


ROLE_ALLOWED_ACCESS_LEVELS: dict[Role, tuple[AccessLevel, ...]] = {
    Role.SUPPORT_AGENT: (AccessLevel.PUBLIC, AccessLevel.SUPPORT),
    Role.SUPPORT_MANAGER: (
        AccessLevel.PUBLIC,
        AccessLevel.SUPPORT,
        AccessLevel.MANAGER_ONLY,
    ),
    Role.FINANCE_ADMIN: (
        AccessLevel.PUBLIC,
        AccessLevel.SUPPORT,
        AccessLevel.MANAGER_ONLY,
        AccessLevel.FINANCE_INTERNAL,
    ),
}

# Max refund amount (in cents) a role is permitted to approve in HITL gates.
ROLE_MAX_REFUND_APPROVAL_CENTS: dict[Role, int] = {
    Role.SUPPORT_AGENT: 0,           # Cannot approve refunds; may only request
    Role.SUPPORT_MANAGER: 50_000,    # Up to $500.00
    Role.FINANCE_ADMIN: 100_000_000, # Effectively unrestricted ($1M cap)
}


class RequestContext(BaseModel):
    tenant_slug: str = Field(..., min_length=2, max_length=64)
    user_email: str = Field(..., min_length=3, max_length=255)
    role: Role

    @property
    def allowed_access_levels(self) -> list[str]:
        return [lvl.value for lvl in ROLE_ALLOWED_ACCESS_LEVELS[self.role]]

    @property
    def max_refund_approval_cents(self) -> int:
        return ROLE_MAX_REFUND_APPROVAL_CENTS[self.role]

    def can_approve_refund(self, amount_cents: int) -> bool:
        return amount_cents > 0 and amount_cents <= self.max_refund_approval_cents


async def get_request_context(
    x_tenant_slug: str = Header(default="acme-cloud", alias="X-Tenant-Slug"),
    x_user_email: str = Header(default="maya.agent@acme.test", alias="X-User-Email"),
    x_user_role: str = Header(default=Role.SUPPORT_AGENT.value, alias="X-User-Role"),
) -> RequestContext:
    """Resolve tenant and role context from headers (demo RBAC switcher & API auth)."""
    try:
        role = Role(x_user_role)
    except ValueError as exc:
        valid = ", ".join(r.value for r in Role)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=f"Invalid X-User-Role '{x_user_role}'. Must be one of: {valid}",
        ) from exc

    tenant_clean = x_tenant_slug.strip().lower()
    if not tenant_clean:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="X-Tenant-Slug header cannot be empty.",
        )

    return RequestContext(
        tenant_slug=tenant_clean,
        user_email=x_user_email.strip().lower(),
        role=role,
    )
