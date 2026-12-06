"""Custom MCP Server exposing 4 typed, RBAC-enforced, idempotent support & refund tools.

Transport: Official MCP Python SDK (`mcp.server.MCPServer`) over Streamable HTTP at `/mcp`,
mounted inside FastAPI with shared-secret token auth + per-request server-side RBAC context.

Tools exposed:
  1. `lookup_order(order_number)`
  2. `check_payment_status(order_number)`
  3. `create_support_ticket(order_number, subject, description, priority, idempotency_key, ...)`
  4. `trigger_n8n_refund_flow(refund_request_id, idempotency_key)`
"""

from __future__ import annotations

import hmac
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import FastAPI
from mcp.server import MCPServer
from pydantic import ValidationError
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from src.auth import (
    CallerContext,
    Role,
    get_caller_context,
    reset_caller_context,
    set_caller_context,
)
from src.config import MCPSettings, get_mcp_settings
from src.db import MCPDatabase
from src.schemas import (
    CheckPaymentStatusInput,
    CreateSupportTicketInput,
    LookupOrderInput,
    TriggerRefundFlowInput,
)
from src.tools import MCPToolError, MCPToolService


class MCPAuthMiddleware:
    """ASGI middleware enforcing `X-MCP-Token` and server-side RBAC headers on `/mcp`."""

    def __init__(self, app: ASGIApp, settings: MCPSettings) -> None:
        self._app = app
        self._settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        path: str = scope.get("path", "")
        if not (path == "/mcp" or path.startswith("/mcp/")):
            await self._app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}

        # 1. Verify internal shared secret token
        token = headers.get("x-mcp-token", "").strip()
        if not token:
            auth_header = headers.get("authorization", "").strip()
            if auth_header.lower().startswith("bearer "):
                token = auth_header[7:].strip()

        expected = self._settings.mcp_internal_token.strip()
        if not token or not hmac.compare_digest(token, expected):
            resp = JSONResponse(
                status_code=401,
                content={"error": "UNAUTHORIZED", "detail": "Invalid or missing X-MCP-Token."},
            )
            await resp(scope, receive, send)
            return

        # 2. Extract and validate tenant & role headers (server-side RBAC boundary)
        tenant_slug = headers.get("x-tenant-slug", "").strip().lower()
        user_email = headers.get("x-user-email", "").strip().lower()
        role_raw = headers.get("x-user-role", "").strip()

        if not tenant_slug or not user_email:
            resp = JSONResponse(
                status_code=400,
                content={
                    "error": "MISSING_CALLER_CONTEXT",
                    "detail": "Headers X-Tenant-Slug and X-User-Email are required.",
                },
            )
            await resp(scope, receive, send)
            return

        try:
            role = Role(role_raw)
        except ValueError:
            valid = ", ".join(r.value for r in Role)
            resp = JSONResponse(
                status_code=403,
                content={
                    "error": "INVALID_ROLE",
                    "detail": f"Invalid X-User-Role '{role_raw}'. Must be one of: {valid}",
                },
            )
            await resp(scope, receive, send)
            return

        caller = CallerContext(tenant_slug=tenant_slug, user_email=user_email, role=role)
        ctx_token = set_caller_context(caller)
        try:
            await self._app(scope, receive, send)
        finally:
            reset_caller_context(ctx_token)


def build_mcp_server(tool_service_getter) -> MCPServer:
    """Create the Official MCP SDK server and register all 4 validated business tools."""
    mcp = MCPServer(
        name="agentic-ops-mcp-server",
        instructions=(
            "Enterprise SaaS Support & Refund Operations MCP Server. "
            "All calls are strictly scoped by authenticated server-side tenant & role headers. "
            "Never attempt to settle refunds on disputed orders or without human approval."
        ),
    )

    @mcp.tool(
        name="lookup_order",
        description=(
            "Look up an order and its customer details (plan tier, LTV, 90-day refund count, "
            "line items, purchase date, status) strictly scoped to the caller's tenant."
        ),
    )
    async def lookup_order(order_number: str) -> dict[str, Any]:
        ctx = get_caller_context()
        try:
            inp = LookupOrderInput(order_number=order_number)
        except ValidationError as exc:
            raise MCPToolError("ERR_INVALID_INPUT", str(exc)) from exc
        svc: MCPToolService = tool_service_getter()
        result = await svc.lookup_order(ctx, inp)
        return result.model_dump(mode="json")

    @mcp.tool(
        name="check_payment_status",
        description=(
            "Inspect payment intent status, 14-day refund eligibility window, active bank "
            "chargeback dispute blocks, serial-refund flags, and existing refund requests."
        ),
    )
    async def check_payment_status(order_number: str) -> dict[str, Any]:
        ctx = get_caller_context()
        try:
            inp = CheckPaymentStatusInput(order_number=order_number)
        except ValidationError as exc:
            raise MCPToolError("ERR_INVALID_INPUT", str(exc)) from exc
        svc: MCPToolService = tool_service_getter()
        result = await svc.check_payment_status(ctx, inp)
        return result.model_dump(mode="json")

    @mcp.tool(
        name="create_support_ticket",
        description=(
            "Create an idempotent, tenant-scoped support ticket (priority P1-P4) linked to an "
            "order or customer. Reusing the same idempotency_key safely replays the original ticket."
        ),
    )
    async def create_support_ticket(
        subject: str,
        description: str,
        priority: Literal["P1", "P2", "P3", "P4"],
        idempotency_key: str,
        order_number: str | None = None,
        customer_external_id: str | None = None,
    ) -> dict[str, Any]:
        ctx = get_caller_context()
        try:
            inp = CreateSupportTicketInput(
                order_number=order_number,
                customer_external_id=customer_external_id,
                subject=subject,
                description=description,
                priority=priority,
                idempotency_key=idempotency_key,
            )
        except ValidationError as exc:
            raise MCPToolError("ERR_INVALID_INPUT", str(exc)) from exc
        svc: MCPToolService = tool_service_getter()
        result = await svc.create_support_ticket(ctx, inp)
        return result.model_dump(mode="json")

    @mcp.tool(
        name="trigger_n8n_refund_flow",
        description=(
            "Dispatch an APPROVED refund request to the n8n refund settlement webhook. "
            "Deterministically enforces HITL approval status, role dollar caps "
            "(support_manager <= $500, finance_admin > $500), disputed-order blocking, "
            "idempotency replay, and exponential retry backoff."
        ),
    )
    async def trigger_n8n_refund_flow(
        refund_request_id: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        ctx = get_caller_context()
        try:
            inp = TriggerRefundFlowInput(
                refund_request_id=refund_request_id,
                idempotency_key=idempotency_key,
            )
        except ValidationError as exc:
            raise MCPToolError("ERR_INVALID_INPUT", str(exc)) from exc
        svc: MCPToolService = tool_service_getter()
        result = await svc.trigger_n8n_refund_flow(ctx, inp)
        return result.model_dump(mode="json")

    return mcp


def create_app(
    settings: MCPSettings | None = None,
    *,
    init_db: bool = True,
    http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    cfg = settings or get_mcp_settings()
    state_holder: dict[str, Any] = {"tool_service": None}

    mcp = build_mcp_server(lambda: state_holder["tool_service"])
    mcp_http_app = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        host="0.0.0.0",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        async with mcp.session_manager.run():
            if init_db:
                db = MCPDatabase(cfg)
                await db.connect()
                svc = MCPToolService(db=db, settings=cfg, http_client=http_client)
                app.state.db = db
                app.state.tool_service = svc
                state_holder["tool_service"] = svc
                try:
                    yield
                finally:
                    await db.disconnect()
            else:
                app.state.db = None
                app.state.tool_service = None
                yield

    app = FastAPI(
        title="Agentic Ops MCP Server",
        version=cfg.service_version,
        lifespan=lifespan,
    )
    app.state.mcp = mcp

    @app.get("/health")
    async def health() -> dict[str, Any]:
        db: MCPDatabase | None = getattr(app.state, "db", None)
        db_status = await db.check_health() if db is not None else {"connected": False}
        tools = await mcp.list_tools()
        return {
            "status": "ok" if db_status.get("connected") else "degraded",
            "service": cfg.service_name,
            "version": cfg.service_version,
            "transport": "streamable_http",
            "mcp_endpoint": "/mcp",
            "tools_registered": [t.name for t in tools],
            "database": db_status,
        }

    # Mount at "/" so Streamable HTTP serves `/mcp` directly without trailing-slash redirect
    app.mount("/", mcp_http_app)
    app.add_middleware(MCPAuthMiddleware, settings=cfg)
    return app


app = create_app()
