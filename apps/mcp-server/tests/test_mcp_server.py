"""Milestone 3 tests: MCP Streamable HTTP protocol, RBAC, idempotency, and n8n retry backoff."""

from __future__ import annotations

import json
import uuid
from typing import Any

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient

from src.config import MCPSettings, get_mcp_settings
from src.server import create_app


def _db_available() -> bool:
    settings = get_mcp_settings()
    try:
        with psycopg.connect(settings.database_url, connect_timeout=2) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1 FROM orders WHERE order_number = 'ORD-1042'")
            return cur.fetchone() is not None
    except Exception:  # noqa: BLE001
        return False


requires_seeded_db = pytest.mark.skipif(
    not _db_available(),
    reason="Seeded PostgreSQL database is not reachable.",
)


def _mcp_headers(
    settings: MCPSettings,
    *,
    tenant_slug: str = "acme-cloud",
    user_email: str = "maya.agent@acme.test",
    role: str = "support_agent",
    token: str | None = None,
) -> dict[str, str]:
    return {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "X-MCP-Token": token if token is not None else settings.mcp_internal_token,
        "X-Tenant-Slug": tenant_slug,
        "X-User-Email": user_email,
        "X-User-Role": role,
    }


def _mcp_rpc(
    client: TestClient,
    headers: dict[str, str],
    method: str,
    params: dict[str, Any] | None = None,
    req_id: int = 1,
) -> dict[str, Any]:
    payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        payload["params"] = params
    resp = client.post("/mcp", headers=headers, json=payload)
    assert resp.status_code == 200, f"Unexpected HTTP {resp.status_code}: {resp.text}"
    return resp.json()


def _parse_tool_result(rpc_body: dict[str, Any]) -> tuple[bool, Any]:
    """Return (is_error, parsed_content) from an MCP `tools/call` JSON-RPC response."""
    assert "result" in rpc_body, f"Expected JSON-RPC result, got: {rpc_body}"
    res = rpc_body["result"]
    is_error = bool(res.get("isError", False))
    if not is_error and "structuredContent" in res and res["structuredContent"] is not None:
        return False, res["structuredContent"]
    text = "".join(
        block.get("text", "")
        for block in res.get("content", [])
        if isinstance(block, dict) and block.get("type") == "text"
    )
    if is_error:
        return True, text
    try:
        return False, json.loads(text)
    except ValueError:
        return False, text


# -----------------------------------------------------------------------------
# Auth Middleware & MCP Handshake Tests (no DB required)
# -----------------------------------------------------------------------------
def test_health_and_auth_middleware_boundaries() -> None:
    cfg = MCPSettings(mcp_internal_token="unit-test-secret")
    app = create_app(settings=cfg, init_db=False)

    with TestClient(app) as client:
        # 1. Health endpoint is accessible and reports all 4 MCP tools
        h = client.get("/health")
        assert h.status_code == 200
        body = h.json()
        assert body["transport"] == "streamable_http"
        assert set(body["tools_registered"]) == {
            "lookup_order",
            "check_payment_status",
            "create_support_ticket",
            "trigger_n8n_refund_flow",
        }

        # 2. Missing / wrong token -> 401
        r_unauth = client.post(
            "/mcp",
            headers=_mcp_headers(cfg, token="wrong-secret"),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r_unauth.status_code == 401

        # 3. Invalid role -> 403
        r_role = client.post(
            "/mcp",
            headers=_mcp_headers(cfg, role="super_admin"),
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        )
        assert r_role.status_code == 403

        # 4. Valid auth -> MCP `initialize` + `tools/list` succeeds
        headers = _mcp_headers(cfg)
        init_body = _mcp_rpc(
            client,
            headers,
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "pytest-mcp-client", "version": "1.0.0"},
            },
        )
        assert init_body["result"]["serverInfo"]["name"] == "agentic-ops-mcp-server"

        list_body = _mcp_rpc(client, headers, "tools/list", req_id=2)
        tool_names = {t["name"] for t in list_body["result"]["tools"]}
        assert tool_names == {
            "lookup_order",
            "check_payment_status",
            "create_support_ticket",
            "trigger_n8n_refund_flow",
        }


# -----------------------------------------------------------------------------
# Live Postgres MCP Tool Tests (RBAC, Tenant Isolation, Idempotency, Retry)
# -----------------------------------------------------------------------------
@requires_seeded_db
def test_lookup_order_and_cross_tenant_isolation() -> None:
    cfg = get_mcp_settings()
    app = create_app(settings=cfg, init_db=True)

    with TestClient(app) as client:
        acme_agent = _mcp_headers(cfg, tenant_slug="acme-cloud", role="support_agent")
        acme_fin = _mcp_headers(
            cfg,
            tenant_slug="acme-cloud",
            user_email="nadia.fin@acme.test",
            role="finance_admin",
        )
        globex_agent = _mcp_headers(
            cfg,
            tenant_slug="globex-retail",
            user_email="alex.agent@globex.test",
            role="support_agent",
        )

        # Positive lookup within tenant
        rpc = _mcp_rpc(
            client,
            acme_agent,
            "tools/call",
            {"name": "lookup_order", "arguments": {"order_number": "ORD-1042"}},
        )
        is_err, data = _parse_tool_result(rpc)
        assert not is_err
        assert data["order_number"] == "ORD-1042"
        assert data["status"] == "duplicate_charge"
        assert data["amount_cents"] == 14900
        assert data["customer"]["tier"] == "pro"

        # Cross-tenant isolation: acme finance_admin CANNOT see globex order GLX-9001
        rpc_cross1 = _mcp_rpc(
            client,
            acme_fin,
            "tools/call",
            {"name": "lookup_order", "arguments": {"order_number": "GLX-9001"}},
            req_id=2,
        )
        is_err1, err_txt1 = _parse_tool_result(rpc_cross1)
        assert is_err1
        assert "ERR_ORDER_NOT_FOUND" in err_txt1

        # Cross-tenant isolation: globex CANNOT see acme order ORD-1042
        rpc_cross2 = _mcp_rpc(
            client,
            globex_agent,
            "tools/call",
            {"name": "lookup_order", "arguments": {"order_number": "ORD-1042"}},
            req_id=3,
        )
        is_err2, err_txt2 = _parse_tool_result(rpc_cross2)
        assert is_err2
        assert "ERR_ORDER_NOT_FOUND" in err_txt2

        # Positive lookup for globex own order
        rpc_glx = _mcp_rpc(
            client,
            globex_agent,
            "tools/call",
            {"name": "lookup_order", "arguments": {"order_number": "GLX-9001"}},
            req_id=4,
        )
        is_err3, glx_data = _parse_tool_result(rpc_glx)
        assert not is_err3
        assert glx_data["order_number"] == "GLX-9001"
        assert glx_data["tenant_slug"] == "globex-retail"


@requires_seeded_db
def test_check_payment_status_dispute_block_and_role_redaction() -> None:
    cfg = get_mcp_settings()
    app = create_app(settings=cfg, init_db=True)

    with TestClient(app) as client:
        agent_h = _mcp_headers(cfg, role="support_agent")
        fin_h = _mcp_headers(cfg, user_email="nadia.fin@acme.test", role="finance_admin")

        # ORD-1046 is actively disputed -> dispute_active=True & blocked reason populated
        rpc_disp = _mcp_rpc(
            client,
            agent_h,
            "tools/call",
            {"name": "check_payment_status", "arguments": {"order_number": "ORD-1046"}},
        )
        is_err, disp_data = _parse_tool_result(rpc_disp)
        assert not is_err
        assert disp_data["dispute_active"] is True
        assert "CHARGEBACK-REVIEW" in disp_data["refund_blocked_reason"]

        # ORD-1047 has 4 refunds in 90d -> agent sees flag without internal finance code
        rpc_agent = _mcp_rpc(
            client,
            agent_h,
            "tools/call",
            {"name": "check_payment_status", "arguments": {"order_number": "ORD-1047"}},
            req_id=2,
        )
        is_err_a, data_a = _parse_tool_result(rpc_agent)
        assert not is_err_a
        assert data_a["serial_refund_flag"] is True
        assert data_a["internal_risk_code"] is None

        # finance_admin DOES receive FIN-ABUSE-3X internal risk code
        rpc_fin = _mcp_rpc(
            client,
            fin_h,
            "tools/call",
            {"name": "check_payment_status", "arguments": {"order_number": "ORD-1047"}},
            req_id=3,
        )
        is_err_f, data_f = _parse_tool_result(rpc_fin)
        assert not is_err_f
        assert data_f["internal_risk_code"] == "FIN-ABUSE-3X"


@requires_seeded_db
def test_create_support_ticket_is_idempotent() -> None:
    cfg = get_mcp_settings()
    app = create_app(settings=cfg, init_db=True)
    idemp_key = f"pytest-ticket-{uuid.uuid4().hex[:10]}"

    try:
        with TestClient(app) as client:
            agent_h = _mcp_headers(cfg, role="support_agent")
            args = {
                "order_number": "ORD-1046",
                "subject": "CHARGEBACK-REVIEW: Active Visa dispute on ORD-1046",
                "description": "Order is disputed; escalated to Finance without issuing refund.",
                "priority": "P2",
                "idempotency_key": idemp_key,
            }

            rpc1 = _mcp_rpc(
                client, agent_h, "tools/call", {"name": "create_support_ticket", "arguments": args}
            )
            err1, t1 = _parse_tool_result(rpc1)
            assert not err1
            assert t1["idempotent_replay"] is False
            assert t1["priority"] == "P2"
            assert t1["ticket_number"].startswith("TKT-")

            # Exact replay returns identical ticket without inserting a duplicate row
            rpc2 = _mcp_rpc(
                client,
                agent_h,
                "tools/call",
                {"name": "create_support_ticket", "arguments": args},
                req_id=2,
            )
            err2, t2 = _parse_tool_result(rpc2)
            assert not err2
            assert t2["idempotent_replay"] is True
            assert t2["ticket_id"] == t1["ticket_id"]
            assert t2["ticket_number"] == t1["ticket_number"]
    finally:
        with psycopg.connect(cfg.database_url) as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM support_tickets WHERE idempotency_key = %s", (idemp_key,))
            cur.execute("DELETE FROM idempotency_keys WHERE idempotency_key = %s", (idemp_key,))
            conn.commit()


@requires_seeded_db
def test_trigger_n8n_refund_flow_guardrails_retry_and_idempotency() -> None:
    """Verify role caps, HITL approval, disputed-order block, retry backoff, and idempotency."""
    base_cfg = get_mcp_settings()
    cfg = base_cfg.model_copy(
        update={
            "n8n_retry_attempts": 3,
            "n8n_retry_base_seconds": 0.01,  # fast backoff for deterministic unit tests
        }
    )

    webhook_calls: list[dict[str, Any]] = []

    def mock_n8n_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers.get("x-webhook-secret") == cfg.n8n_webhook_secret
        body = json.loads(request.content.decode("utf-8"))
        webhook_calls.append(body)
        # Fail first 2 attempts with transient 503/502, succeed on attempt 3
        if len(webhook_calls) == 1:
            return httpx.Response(503, text="n8n worker temporarily unavailable")
        if len(webhook_calls) == 2:
            return httpx.Response(502, text="bad gateway")
        return httpx.Response(
            200,
            json={
                "status": "settled",
                "execution_id": "n8n-exec-test-9001",
                "payout_reference": f"re_acme_{body['order_number'].lower()}",
            },
        )

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(mock_n8n_handler))
    app = create_app(settings=cfg, init_db=True, http_client=mock_http)

    run_tag = uuid.uuid4().hex[:8]
    created_rr_ids: list[str] = []
    created_idemp_keys: list[str] = []

    # Seed 3 temporary refund requests directly in Postgres to test every guardrail branch
    with psycopg.connect(cfg.database_url) as conn, conn.cursor() as cur:
        cur.execute("SELECT id FROM tenants WHERE slug = 'acme-cloud'")
        tenant_id = cur.fetchone()[0]

        cur.execute(
            "SELECT email, id FROM users WHERE tenant_id = %s", (tenant_id,)
        )
        users = {email: uid for email, uid in cur.fetchall()}

        cur.execute(
            "SELECT order_number, id FROM orders WHERE tenant_id = %s", (tenant_id,)
        )
        orders = {num: oid for num, oid in cur.fetchall()}

        # RR1: pending_approval ($149.00 on ORD-1042)
        rr1_key = f"rr-pending-{run_tag}"
        cur.execute(
            """
            INSERT INTO refund_requests (
                tenant_id, order_id, amount_cents, reason, policy_code,
                status, requested_by_user_id, idempotency_key
            )
            VALUES (%s, %s, 14900, 'Duplicate charge', 'ERR-DUP-CHG',
                    'pending_approval', %s, %s)
            RETURNING id
            """,
            (tenant_id, orders["ORD-1042"], users["maya.agent@acme.test"], rr1_key),
        )
        rr_pending_id = str(cur.fetchone()[0])
        created_rr_ids.append(rr_pending_id)

        # RR2: erroneously approved on DISPUTED order ORD-1046 -> MCP must still block!
        rr2_key = f"rr-disputed-{run_tag}"
        cur.execute(
            """
            INSERT INTO refund_requests (
                tenant_id, order_id, amount_cents, reason, policy_code,
                status, requested_by_user_id, approved_by_user_id, idempotency_key
            )
            VALUES (%s, %s, 29900, 'Disputed test', 'POL-14D-STD',
                    'approved', %s, %s, %s)
            RETURNING id
            """,
            (
                tenant_id,
                orders["ORD-1046"],
                users["maya.agent@acme.test"],
                users["kavinda.mgr@acme.test"],
                rr2_key,
            ),
        )
        rr_disputed_id = str(cur.fetchone()[0])
        created_rr_ids.append(rr_disputed_id)

        # RR3: approved high-value $1,250.00 on ORD-1045 by finance_admin
        rr3_key = f"rr-highval-{run_tag}"
        cur.execute(
            """
            INSERT INTO refund_requests (
                tenant_id, order_id, amount_cents, reason, policy_code,
                status, requested_by_user_id, approved_by_user_id, idempotency_key
            )
            VALUES (%s, %s, 125000, 'Enterprise duplicate capture', 'ERR-DUP-CHG',
                    'approved', %s, %s, %s)
            RETURNING id
            """,
            (
                tenant_id,
                orders["ORD-1045"],
                users["maya.agent@acme.test"],
                users["nadia.fin@acme.test"],
                rr3_key,
            ),
        )
        rr_highval_id = str(cur.fetchone()[0])
        created_rr_ids.append(rr_highval_id)
        conn.commit()

    try:
        with TestClient(app) as client:
            agent_h = _mcp_headers(cfg, role="support_agent")
            mgr_h = _mcp_headers(
                cfg, user_email="kavinda.mgr@acme.test", role="support_manager"
            )
            fin_h = _mcp_headers(
                cfg, user_email="nadia.fin@acme.test", role="finance_admin"
            )

            # Guardrail 1: support_agent CANNOT trigger refund settlement
            k1 = f"settle-agent-{run_tag}"
            created_idemp_keys.append(k1)
            err, msg = _parse_tool_result(
                _mcp_rpc(
                    client,
                    agent_h,
                    "tools/call",
                    {
                        "name": "trigger_n8n_refund_flow",
                        "arguments": {"refund_request_id": rr_highval_id, "idempotency_key": k1},
                    },
                )
            )
            assert err and "ERR_INSUFFICIENT_ROLE" in msg
            assert len(webhook_calls) == 0

            # Guardrail 2: pending_approval refund CANNOT settle even for manager
            k2 = f"settle-pending-{run_tag}"
            created_idemp_keys.append(k2)
            err, msg = _parse_tool_result(
                _mcp_rpc(
                    client,
                    mgr_h,
                    "tools/call",
                    {
                        "name": "trigger_n8n_refund_flow",
                        "arguments": {"refund_request_id": rr_pending_id, "idempotency_key": k2},
                    },
                    req_id=2,
                )
            )
            assert err and "ERR_REFUND_NOT_APPROVED" in msg
            assert len(webhook_calls) == 0

            # Guardrail 3: disputed order is ALWAYS blocked
            k3 = f"settle-disputed-{run_tag}"
            created_idemp_keys.append(k3)
            err, msg = _parse_tool_result(
                _mcp_rpc(
                    client,
                    mgr_h,
                    "tools/call",
                    {
                        "name": "trigger_n8n_refund_flow",
                        "arguments": {"refund_request_id": rr_disputed_id, "idempotency_key": k3},
                    },
                    req_id=3,
                )
            )
            assert err and "ERR_ORDER_DISPUTED" in msg
            assert len(webhook_calls) == 0

            # Guardrail 4: support_manager CANNOT settle $1,250.00 (> $500 cap)
            k4 = f"settle-mgr-cap-{run_tag}"
            created_idemp_keys.append(k4)
            err, msg = _parse_tool_result(
                _mcp_rpc(
                    client,
                    mgr_h,
                    "tools/call",
                    {
                        "name": "trigger_n8n_refund_flow",
                        "arguments": {"refund_request_id": rr_highval_id, "idempotency_key": k4},
                    },
                    req_id=4,
                )
            )
            assert err and "ERR_EXCEEDS_ROLE_CAP" in msg
            assert len(webhook_calls) == 0

            # Happy path + retry backoff: finance_admin settles $1,250.00 after 2 transient 5xxs
            k5 = f"settle-fin-ok-{run_tag}"
            created_idemp_keys.append(k5)
            err, res = _parse_tool_result(
                _mcp_rpc(
                    client,
                    fin_h,
                    "tools/call",
                    {
                        "name": "trigger_n8n_refund_flow",
                        "arguments": {"refund_request_id": rr_highval_id, "idempotency_key": k5},
                    },
                    req_id=5,
                )
            )
            assert not err
            assert res["status"] == "settled"
            assert res["attempts_used"] == 3
            assert res["n8n_execution_id"] == "n8n-exec-test-9001"
            assert res["payout_reference"] == "re_acme_ord-1045"
            assert res["idempotent_replay"] is False
            assert len(webhook_calls) == 3

            # Idempotency replay: calling again with same key does NOT re-call n8n
            err_rep, res_rep = _parse_tool_result(
                _mcp_rpc(
                    client,
                    fin_h,
                    "tools/call",
                    {
                        "name": "trigger_n8n_refund_flow",
                        "arguments": {"refund_request_id": rr_highval_id, "idempotency_key": k5},
                    },
                    req_id=6,
                )
            )
            assert not err_rep
            assert res_rep["idempotent_replay"] is True
            assert res_rep["n8n_execution_id"] == "n8n-exec-test-9001"
            assert len(webhook_calls) == 3  # zero extra webhook calls!
    finally:
        with psycopg.connect(cfg.database_url) as conn, conn.cursor() as cur:
            # Restore seeded ORD-1045 status and remove temporary test rows
            cur.execute(
                "UPDATE orders SET status = 'duplicate_charge' WHERE order_number = 'ORD-1045'"
            )
            cur.execute(
                "DELETE FROM refund_requests WHERE id = ANY(%s::uuid[])", (created_rr_ids,)
            )
            cur.execute(
                "DELETE FROM idempotency_keys WHERE idempotency_key = ANY(%s)",
                (created_idemp_keys,),
            )
            conn.commit()
