"""Unit tests for Milestone 1: RBAC boundaries, approval caps, and system endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.auth import RequestContext, Role
from app.main import create_app


def _make_client() -> TestClient:
    return TestClient(create_app(init_db=False))


def test_support_agent_cannot_access_manager_or_finance_docs() -> None:
    ctx = RequestContext(
        tenant_slug="acme-cloud",
        user_email="maya.agent@acme.test",
        role=Role.SUPPORT_AGENT,
    )
    assert ctx.allowed_access_levels == ["public", "support"]
    assert "manager_only" not in ctx.allowed_access_levels
    assert "finance_internal" not in ctx.allowed_access_levels
    assert ctx.can_approve_refund(100) is False


def test_support_manager_approval_cap_enforced() -> None:
    ctx = RequestContext(
        tenant_slug="acme-cloud",
        user_email="kavinda.mgr@acme.test",
        role=Role.SUPPORT_MANAGER,
    )
    assert ctx.allowed_access_levels == ["public", "support", "manager_only"]
    assert "finance_internal" not in ctx.allowed_access_levels
    assert ctx.can_approve_refund(50_000) is True   # Exactly $500.00
    assert ctx.can_approve_refund(50_001) is False  # Over $500.00 requires finance_admin


def test_finance_admin_full_access_and_high_value_approval() -> None:
    ctx = RequestContext(
        tenant_slug="acme-cloud",
        user_email="nadia.fin@acme.test",
        role=Role.FINANCE_ADMIN,
    )
    assert ctx.allowed_access_levels == [
        "public",
        "support",
        "manager_only",
        "finance_internal",
    ]
    assert ctx.can_approve_refund(125_000) is True  # $1,250.00


def test_context_endpoint_rejects_invalid_role() -> None:
    with _make_client() as client:
        resp = client.get(
            "/api/v1/context",
            headers={"X-Tenant-Slug": "acme-cloud", "X-User-Role": "super_hacker"},
        )
        assert resp.status_code == 403


def test_context_endpoint_returns_expected_rbac_scope() -> None:
    with _make_client() as client:
        resp = client.get(
            "/api/v1/context",
            headers={
                "X-Tenant-Slug": "acme-cloud",
                "X-User-Email": "kavinda.mgr@acme.test",
                "X-User-Role": "support_manager",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["tenant_slug"] == "acme-cloud"
        assert body["role"] == "support_manager"
        assert body["allowed_access_levels"] == ["public", "support", "manager_only"]
        assert body["max_refund_approval_cents"] == 50_000


def test_health_endpoint_reports_gemini_config() -> None:
    with _make_client() as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["llm_provider"] == "google_gemini"
        assert body["chat_model"] == "gemini-3.5-flash-lite"
        assert body["embedding_model"] == "gemini-embedding-001"
