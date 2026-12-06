"""Core business logic for the 4 typed, RBAC-enforced, idempotent MCP tools."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
from mcp.server.mcpserver.exceptions import ToolError

from src.auth import ROLE_MAX_REFUND_APPROVAL_CENTS, CallerContext, Role
from src.config import MCPSettings
from src.db import MCPDatabase
from src.schemas import (
    CheckPaymentStatusInput,
    CheckPaymentStatusOutput,
    CreateSupportTicketInput,
    CreateSupportTicketOutput,
    CustomerInfo,
    LookupOrderInput,
    LookupOrderOutput,
    OrderLineItem,
    RefundRequestSummary,
    TriggerRefundFlowInput,
    TriggerRefundFlowOutput,
)

logger = logging.getLogger(__name__)


class MCPToolError(ToolError):
    """Structured, deterministic MCP ToolError returned cleanly to clients (`isError=True`)."""

    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "error": True,
            "code": self.code,
            "message": self.message,
            "details": self.details,
        }


class MCPToolService:
    """Implements all 4 MCP operations against PostgreSQL and n8n with strict RBAC."""

    def __init__(
        self,
        db: MCPDatabase,
        settings: MCPSettings,
        *,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._http_client = http_client

    def _require_pool(self):
        if self._db is None or self._db.pool is None:
            raise MCPToolError("ERR_DB_UNAVAILABLE", "Database connection pool is not initialized.")
        return self._db.pool

    async def _resolve_tenant_and_actor(
        self, cur, ctx: CallerContext
    ) -> tuple[str, str | None]:
        await cur.execute("SELECT id FROM tenants WHERE slug = %s", (ctx.tenant_slug,))
        tenant_row = await cur.fetchone()
        if tenant_row is None:
            raise MCPToolError(
                "ERR_TENANT_NOT_FOUND", f"Tenant '{ctx.tenant_slug}' does not exist."
            )
        tenant_id = str(tenant_row[0])

        await cur.execute(
            "SELECT id FROM users WHERE tenant_id = %s AND email = %s",
            (tenant_id, ctx.user_email),
        )
        user_row = await cur.fetchone()
        actor_user_id = str(user_row[0]) if user_row else None
        return tenant_id, actor_user_id

    async def _write_audit(
        self,
        cur,
        *,
        tenant_id: str,
        actor_user_id: str | None,
        action: str,
        resource_type: str,
        resource_id: str | None,
        payload: dict[str, Any],
    ) -> None:
        await cur.execute(
            """
            INSERT INTO audit_logs (
                tenant_id, actor_user_id, action, resource_type, resource_id, payload
            )
            VALUES (%s, %s, %s, %s, %s, %s::jsonb)
            """,
            (tenant_id, actor_user_id, action, resource_type, resource_id, json.dumps(payload)),
        )

    # -------------------------------------------------------------------------
    # Tool 1: lookup_order
    # -------------------------------------------------------------------------
    async def lookup_order(
        self, ctx: CallerContext, payload: LookupOrderInput
    ) -> LookupOrderOutput:
        pool = self._require_pool()
        order_num = payload.order_number.strip().upper()

        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, actor_user_id = await self._resolve_tenant_and_actor(cur, ctx)
            await cur.execute(
                """
                SELECT
                    o.id,
                    o.order_number,
                    o.status,
                    o.amount_cents,
                    o.currency,
                    o.payment_intent_id,
                    o.items_json,
                    o.notes,
                    o.purchased_at,
                    c.external_id,
                    c.name,
                    c.email,
                    c.tier,
                    c.lifetime_value_cents,
                    c.refund_count_90d
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                WHERE o.tenant_id = %s
                  AND o.order_number = %s
                """,
                (tenant_id, order_num),
            )
            row = await cur.fetchone()
            if row is None:
                raise MCPToolError(
                    "ERR_ORDER_NOT_FOUND",
                    f"Order '{order_num}' was not found for tenant '{ctx.tenant_slug}'.",
                )

            await self._write_audit(
                cur,
                tenant_id=tenant_id,
                actor_user_id=actor_user_id,
                action="mcp.lookup_order",
                resource_type="order",
                resource_id=str(row[0]),
                payload={"order_number": order_num, "role": ctx.role.value},
            )
            await conn.commit()

        purchased_at: datetime = row[8]
        now = datetime.now(UTC)
        days_since = max(0, (now - purchased_at.astimezone(UTC)).days)
        raw_items = row[6] or []

        return LookupOrderOutput(
            order_id=str(row[0]),
            tenant_slug=ctx.tenant_slug,
            order_number=str(row[1]),
            status=str(row[2]),
            amount_cents=int(row[3]),
            amount_usd=round(int(row[3]) / 100.0, 2),
            currency=str(row[4]),
            payment_intent_id=str(row[5]),
            items=[OrderLineItem.model_validate(item) for item in raw_items],
            notes=row[7],
            purchased_at=purchased_at,
            days_since_purchase=days_since,
            customer=CustomerInfo(
                external_id=str(row[9]),
                name=str(row[10]),
                email=str(row[11]),
                tier=row[12],
                lifetime_value_cents=int(row[13]),
                refund_count_90d=int(row[14]),
            ),
        )

    # -------------------------------------------------------------------------
    # Tool 2: check_payment_status
    # -------------------------------------------------------------------------
    async def check_payment_status(
        self, ctx: CallerContext, payload: CheckPaymentStatusInput
    ) -> CheckPaymentStatusOutput:
        pool = self._require_pool()
        order_num = payload.order_number.strip().upper()

        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, actor_user_id = await self._resolve_tenant_and_actor(cur, ctx)
            await cur.execute(
                """
                SELECT
                    o.id,
                    o.order_number,
                    o.status,
                    o.payment_intent_id,
                    o.amount_cents,
                    o.currency,
                    o.purchased_at,
                    c.tier,
                    c.refund_count_90d
                FROM orders o
                JOIN customers c ON c.id = o.customer_id
                WHERE o.tenant_id = %s
                  AND o.order_number = %s
                """,
                (tenant_id, order_num),
            )
            order_row = await cur.fetchone()
            if order_row is None:
                raise MCPToolError(
                    "ERR_ORDER_NOT_FOUND",
                    f"Order '{order_num}' was not found for tenant '{ctx.tenant_slug}'.",
                )

            order_id = str(order_row[0])
            await cur.execute(
                """
                SELECT
                    rr.id,
                    rr.amount_cents,
                    rr.status,
                    rr.policy_code,
                    rr.reason,
                    u.email AS approved_by_email,
                    rr.n8n_execution_id,
                    rr.created_at
                FROM refund_requests rr
                LEFT JOIN users u ON u.id = rr.approved_by_user_id
                WHERE rr.tenant_id = %s
                  AND rr.order_id = %s
                ORDER BY rr.created_at DESC
                """,
                (tenant_id, order_id),
            )
            refund_rows = await cur.fetchall()

            await self._write_audit(
                cur,
                tenant_id=tenant_id,
                actor_user_id=actor_user_id,
                action="mcp.check_payment_status",
                resource_type="order",
                resource_id=order_id,
                payload={"order_number": order_num, "role": ctx.role.value},
            )
            await conn.commit()

        order_status = str(order_row[2])
        purchased_at: datetime = order_row[6]
        days_since = max(0, (datetime.now(UTC) - purchased_at.astimezone(UTC)).days)
        dispute_active = order_status == "disputed"
        refund_count_90d = int(order_row[8])
        serial_refund_flag = refund_count_90d >= 3

        blocked_reason: str | None = None
        if dispute_active:
            blocked_reason = (
                "Active bank chargeback dispute on order. Standard refunds are blocked "
                "to prevent double-debiting; open a P2 ticket tagged CHARGEBACK-REVIEW."
            )
        elif order_status == "refunded":
            blocked_reason = "Order has already been refunded."

        # Internal finance code is only disclosed to finance_admin callers (RBAC defense-in-depth)
        internal_risk_code = (
            "FIN-ABUSE-3X" if (serial_refund_flag and ctx.role == Role.FINANCE_ADMIN) else None
        )

        existing = [
            RefundRequestSummary(
                refund_request_id=str(r[0]),
                amount_cents=int(r[1]),
                status=str(r[2]),
                policy_code=r[3],
                reason=str(r[4]),
                approved_by_email=r[5],
                n8n_execution_id=r[6],
                created_at=r[7],
            )
            for r in refund_rows
        ]

        return CheckPaymentStatusOutput(
            tenant_slug=ctx.tenant_slug,
            order_number=str(order_row[1]),
            order_status=order_status,
            payment_intent_id=str(order_row[3]),
            amount_cents=int(order_row[4]),
            amount_usd=round(int(order_row[4]) / 100.0, 2),
            currency=str(order_row[5]),
            days_since_purchase=days_since,
            within_14d_standard_window=days_since <= 14,
            dispute_active=dispute_active,
            refund_blocked_reason=blocked_reason,
            customer_tier=str(order_row[7]),
            customer_refund_count_90d=refund_count_90d,
            serial_refund_flag=serial_refund_flag,
            internal_risk_code=internal_risk_code,
            existing_refund_requests=existing,
        )

    # -------------------------------------------------------------------------
    # Tool 3: create_support_ticket (Idempotent + Tenant-Scoped + Audited)
    # -------------------------------------------------------------------------
    async def create_support_ticket(
        self, ctx: CallerContext, payload: CreateSupportTicketInput
    ) -> CreateSupportTicketOutput:
        if not payload.order_number and not payload.customer_external_id:
            raise MCPToolError(
                "ERR_INVALID_INPUT",
                "Either 'order_number' or 'customer_external_id' must be provided.",
            )

        pool = self._require_pool()
        op_name = "create_support_ticket"

        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, actor_user_id = await self._resolve_tenant_and_actor(cur, ctx)

            # 1. Idempotency check
            await cur.execute(
                """
                SELECT response_json
                FROM idempotency_keys
                WHERE tenant_id = %s
                  AND operation = %s
                  AND idempotency_key = %s
                """,
                (tenant_id, op_name, payload.idempotency_key),
            )
            cached = await cur.fetchone()
            if cached is not None:
                stored = dict(cached[0])
                stored["idempotent_replay"] = True
                return CreateSupportTicketOutput.model_validate(stored)

            # 2. Resolve order and customer strictly within tenant
            order_id: str | None = None
            resolved_order_number: str | None = None
            customer_id: str | None = None
            customer_ext_id: str | None = None

            if payload.order_number:
                order_num = payload.order_number.strip().upper()
                await cur.execute(
                    """
                    SELECT o.id, o.order_number, c.id, c.external_id
                    FROM orders o
                    JOIN customers c ON c.id = o.customer_id
                    WHERE o.tenant_id = %s
                      AND o.order_number = %s
                    """,
                    (tenant_id, order_num),
                )
                row = await cur.fetchone()
                if row is None:
                    raise MCPToolError(
                        "ERR_ORDER_NOT_FOUND",
                        f"Order '{order_num}' was not found for tenant '{ctx.tenant_slug}'.",
                    )
                order_id = str(row[0])
                resolved_order_number = str(row[1])
                customer_id = str(row[2])
                customer_ext_id = str(row[3])
            else:
                ext_id = payload.customer_external_id.strip().upper()  # type: ignore[union-attr]
                await cur.execute(
                    """
                    SELECT id, external_id
                    FROM customers
                    WHERE tenant_id = %s
                      AND external_id = %s
                    """,
                    (tenant_id, ext_id),
                )
                row = await cur.fetchone()
                if row is None:
                    raise MCPToolError(
                        "ERR_CUSTOMER_NOT_FOUND",
                        f"Customer '{ext_id}' was not found for tenant '{ctx.tenant_slug}'.",
                    )
                customer_id = str(row[0])
                customer_ext_id = str(row[1])

            # 3. Create ticket + persist idempotency record + audit log atomically
            ticket_number = f"TKT-{uuid.uuid4().hex[:8].upper()}"
            await cur.execute(
                """
                INSERT INTO support_tickets (
                    tenant_id, ticket_number, order_id, customer_id,
                    subject, description, priority, status,
                    created_by_user_id, idempotency_key
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, 'open', %s, %s)
                RETURNING id, created_at
                """,
                (
                    tenant_id,
                    ticket_number,
                    order_id,
                    customer_id,
                    payload.subject.strip(),
                    payload.description.strip(),
                    payload.priority,
                    actor_user_id,
                    payload.idempotency_key,
                ),
            )
            inserted = await cur.fetchone()
            ticket_id = str(inserted[0])
            created_at: datetime = inserted[1]

            output = CreateSupportTicketOutput(
                ticket_id=ticket_id,
                ticket_number=ticket_number,
                tenant_slug=ctx.tenant_slug,
                order_number=resolved_order_number,
                customer_external_id=customer_ext_id,
                subject=payload.subject.strip(),
                priority=payload.priority,
                status="open",
                idempotency_key=payload.idempotency_key,
                idempotent_replay=False,
                created_at=created_at.isoformat(),
            )

            await cur.execute(
                """
                INSERT INTO idempotency_keys (
                    idempotency_key, tenant_id, operation, response_json
                )
                VALUES (%s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, operation, idempotency_key) DO NOTHING
                """,
                (
                    payload.idempotency_key,
                    tenant_id,
                    op_name,
                    output.model_dump_json(),
                ),
            )

            await self._write_audit(
                cur,
                tenant_id=tenant_id,
                actor_user_id=actor_user_id,
                action="mcp.create_support_ticket",
                resource_type="support_ticket",
                resource_id=ticket_id,
                payload={
                    "ticket_number": ticket_number,
                    "order_number": resolved_order_number,
                    "priority": payload.priority,
                    "idempotency_key": payload.idempotency_key,
                    "role": ctx.role.value,
                },
            )
            await conn.commit()

        return output

    # -------------------------------------------------------------------------
    # Tool 4: trigger_n8n_refund_flow (HITL Approval + Role Cap + Idempotency + Retry)
    # -------------------------------------------------------------------------
    async def _post_n8n_with_retry(
        self, webhook_payload: dict[str, Any], idempotency_key: str, tenant_slug: str
    ) -> tuple[dict[str, Any], int]:
        """POST refund settlement payload to n8n with exponential retry backoff."""
        attempts = max(1, self._settings.n8n_retry_attempts)
        base_delay = max(0.0, self._settings.n8n_retry_base_seconds)
        headers = {
            "Content-Type": "application/json",
            "X-Webhook-Secret": self._settings.n8n_webhook_secret,
            "X-Idempotency-Key": idempotency_key,
            "X-Tenant-Slug": tenant_slug,
        }

        last_error: str = "Unknown webhook error"
        owns_client = self._http_client is None
        client = self._http_client or httpx.AsyncClient(timeout=self._settings.n8n_timeout_seconds)

        try:
            for attempt in range(1, attempts + 1):
                try:
                    resp = await client.post(
                        self._settings.n8n_refund_webhook_url,
                        json=webhook_payload,
                        headers=headers,
                    )
                    if 200 <= resp.status_code < 300:
                        try:
                            body = resp.json()
                            if not isinstance(body, dict):
                                body = {"raw": body}
                        except ValueError:
                            body = {"raw_text": resp.text}
                        return body, attempt

                    # Do not retry deterministic 4xx failures (except 429 Too Many Requests)
                    if 400 <= resp.status_code < 500 and resp.status_code != 429:
                        raise MCPToolError(
                            "ERR_N8N_WEBHOOK_REJECTED",
                            f"n8n webhook rejected settlement with HTTP {resp.status_code}: "
                            f"{resp.text[:300]}",
                            details={"status_code": resp.status_code, "attempts_used": attempt},
                        )

                    last_error = f"HTTP {resp.status_code}: {resp.text[:200]}"
                except MCPToolError:
                    raise
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = f"{type(exc).__name__}: {exc}"

                if attempt < attempts:
                    delay = base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "n8n webhook attempt %d/%d failed (%s); retrying in %.2fs",
                        attempt,
                        attempts,
                        last_error,
                        delay,
                    )
                    if delay > 0:
                        await asyncio.sleep(delay)

            raise MCPToolError(
                "ERR_N8N_WEBHOOK_FAILED",
                f"n8n refund settlement webhook failed after {attempts} attempts: {last_error}",
                details={"attempts_used": attempts, "last_error": last_error},
            )
        finally:
            if owns_client:
                await client.aclose()

    async def trigger_n8n_refund_flow(
        self, ctx: CallerContext, payload: TriggerRefundFlowInput
    ) -> TriggerRefundFlowOutput:
        pool = self._require_pool()
        op_name = "trigger_n8n_refund_flow"

        # Validate UUID cleanly before hitting Postgres
        try:
            refund_uuid = str(uuid.UUID(payload.refund_request_id))
        except ValueError as exc:
            raise MCPToolError(
                "ERR_INVALID_INPUT",
                f"refund_request_id '{payload.refund_request_id}' is not a valid UUID.",
            ) from exc

        # Step A: Validate idempotency, RBAC, disputed-order guard, and HITL approval
        async with pool.connection() as conn, conn.cursor() as cur:
            tenant_id, actor_user_id = await self._resolve_tenant_and_actor(cur, ctx)

            # 1. Idempotency replay check (returns stored receipt without re-calling n8n)
            await cur.execute(
                """
                SELECT response_json
                FROM idempotency_keys
                WHERE tenant_id = %s
                  AND operation = %s
                  AND idempotency_key = %s
                """,
                (tenant_id, op_name, payload.idempotency_key),
            )
            cached = await cur.fetchone()
            if cached is not None:
                stored = dict(cached[0])
                stored["idempotent_replay"] = True
                return TriggerRefundFlowOutput.model_validate(stored)

            # 2. Caller role floor: support_agent may NEVER trigger refund settlement
            if ctx.max_refund_approval_cents <= 0:
                await self._write_audit(
                    cur,
                    tenant_id=tenant_id,
                    actor_user_id=actor_user_id,
                    action="mcp.trigger_n8n_refund_flow.denied",
                    resource_type="refund_request",
                    resource_id=refund_uuid,
                    payload={"reason": "insufficient_role", "role": ctx.role.value},
                )
                await conn.commit()
                raise MCPToolError(
                    "ERR_INSUFFICIENT_ROLE",
                    f"Role '{ctx.role.value}' is not authorized to trigger refund settlements. "
                    "Requires 'support_manager' (<= $500) or 'finance_admin' (> $500).",
                )

            # 3. Load refund_request + order + approver strictly within caller's tenant
            await cur.execute(
                """
                SELECT
                    rr.id,
                    rr.order_id,
                    rr.amount_cents,
                    rr.currency,
                    rr.reason,
                    rr.policy_code,
                    rr.status,
                    rr.approved_by_user_id,
                    o.order_number,
                    o.status AS order_status,
                    o.payment_intent_id,
                    c.external_id AS customer_external_id,
                    c.email AS customer_email,
                    c.tier AS customer_tier,
                    approver.email AS approver_email,
                    approver.role AS approver_role
                FROM refund_requests rr
                JOIN orders o ON o.id = rr.order_id
                JOIN customers c ON c.id = o.customer_id
                LEFT JOIN users approver ON approver.id = rr.approved_by_user_id
                WHERE rr.id = %s
                  AND rr.tenant_id = %s
                """,
                (refund_uuid, tenant_id),
            )
            row = await cur.fetchone()
            if row is None:
                raise MCPToolError(
                    "ERR_REFUND_NOT_FOUND",
                    f"Refund request '{refund_uuid}' was not found for tenant '{ctx.tenant_slug}'.",
                )

            order_id = str(row[1])
            amount_cents = int(row[2])
            currency = str(row[3])
            reason = str(row[4])
            policy_code = row[5]
            rr_status = str(row[6])
            approved_by_user_id = row[7]
            order_number = str(row[8])
            order_status = str(row[9])
            payment_intent_id = str(row[10])
            customer_ext_id = str(row[11])
            customer_email = str(row[12])
            customer_tier = str(row[13])
            approver_email = row[14]
            approver_role_raw = row[15]

            # 4. Disputed-order hard block (double-debit protection)
            if order_status == "disputed":
                await self._write_audit(
                    cur,
                    tenant_id=tenant_id,
                    actor_user_id=actor_user_id,
                    action="mcp.trigger_n8n_refund_flow.denied",
                    resource_type="refund_request",
                    resource_id=refund_uuid,
                    payload={"reason": "order_disputed", "order_number": order_number},
                )
                await conn.commit()
                raise MCPToolError(
                    "ERR_ORDER_DISPUTED",
                    f"Order '{order_number}' has an active bank chargeback (status='disputed'). "
                    "Refund settlement is blocked to prevent double-debiting.",
                )

            # 5. Enforce HITL approval status
            if rr_status == "settled":
                raise MCPToolError(
                    "ERR_REFUND_ALREADY_SETTLED",
                    f"Refund request '{refund_uuid}' is already settled.",
                )
            if rr_status != "approved" or approved_by_user_id is None:
                await self._write_audit(
                    cur,
                    tenant_id=tenant_id,
                    actor_user_id=actor_user_id,
                    action="mcp.trigger_n8n_refund_flow.denied",
                    resource_type="refund_request",
                    resource_id=refund_uuid,
                    payload={"reason": "not_approved", "current_status": rr_status},
                )
                await conn.commit()
                raise MCPToolError(
                    "ERR_REFUND_NOT_APPROVED",
                    f"Refund request '{refund_uuid}' has status '{rr_status}' and cannot be "
                    "settled until explicitly approved by an authorized human reviewer.",
                )

            # 6. Enforce role dollar caps on BOTH caller and recorded approver
            if not ctx.can_settle_refund(amount_cents):
                await self._write_audit(
                    cur,
                    tenant_id=tenant_id,
                    actor_user_id=actor_user_id,
                    action="mcp.trigger_n8n_refund_flow.denied",
                    resource_type="refund_request",
                    resource_id=refund_uuid,
                    payload={
                        "reason": "caller_exceeds_role_cap",
                        "amount_cents": amount_cents,
                        "caller_role": ctx.role.value,
                        "caller_cap_cents": ctx.max_refund_approval_cents,
                    },
                )
                await conn.commit()
                raise MCPToolError(
                    "ERR_EXCEEDS_ROLE_CAP",
                    f"Refund amount ${amount_cents / 100:.2f} exceeds role '{ctx.role.value}' "
                    f"limit (${ctx.max_refund_approval_cents / 100:.2f}). "
                    "Requires 'finance_admin' approval and settlement.",
                )

            approver_role = Role(approver_role_raw) if approver_role_raw else None
            approver_cap = (
                ROLE_MAX_REFUND_APPROVAL_CENTS[approver_role] if approver_role is not None else 0
            )
            if amount_cents > approver_cap:
                await self._write_audit(
                    cur,
                    tenant_id=tenant_id,
                    actor_user_id=actor_user_id,
                    action="mcp.trigger_n8n_refund_flow.denied",
                    resource_type="refund_request",
                    resource_id=refund_uuid,
                    payload={
                        "reason": "approver_exceeds_role_cap",
                        "amount_cents": amount_cents,
                        "approver_role": approver_role_raw,
                        "approver_cap_cents": approver_cap,
                    },
                )
                await conn.commit()
                raise MCPToolError(
                    "ERR_APPROVER_EXCEEDS_CAP",
                    f"Recorded approver role '{approver_role_raw}' cannot authorize "
                    f"${amount_cents / 100:.2f} (cap ${approver_cap / 100:.2f}).",
                )

        # Step B: Dispatch signed webhook to n8n with exponential retry backoff
        webhook_payload = {
            "refund_request_id": refund_uuid,
            "tenant_slug": ctx.tenant_slug,
            "order_number": order_number,
            "payment_intent_id": payment_intent_id,
            "amount_cents": amount_cents,
            "amount_usd": round(amount_cents / 100.0, 2),
            "currency": currency,
            "policy_code": policy_code,
            "reason": reason,
            "customer_external_id": customer_ext_id,
            "customer_email": customer_email,
            "customer_tier": customer_tier,
            "approved_by_email": approver_email,
            "triggered_by_email": ctx.user_email,
            "triggered_by_role": ctx.role.value,
            "idempotency_key": payload.idempotency_key,
        }

        try:
            webhook_resp, attempts_used = await self._post_n8n_with_retry(
                webhook_payload, payload.idempotency_key, ctx.tenant_slug
            )
        except MCPToolError as exc:
            # Record failed settlement attempt in DB & audit log
            async with pool.connection() as conn, conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE refund_requests
                    SET status = 'failed', updated_at = NOW()
                    WHERE id = %s AND tenant_id = %s
                    """,
                    (refund_uuid, tenant_id),
                )
                await self._write_audit(
                    cur,
                    tenant_id=tenant_id,
                    actor_user_id=actor_user_id,
                    action="mcp.trigger_n8n_refund_flow.failed",
                    resource_type="refund_request",
                    resource_id=refund_uuid,
                    payload={"error_code": exc.code, "error": exc.message},
                )
                await conn.commit()
            raise

        execution_id = str(
            webhook_resp.get("execution_id")
            or webhook_resp.get("n8n_execution_id")
            or f"n8n-exec-{uuid.uuid4().hex[:10]}"
        )
        payout_ref = webhook_resp.get("payout_reference")

        output = TriggerRefundFlowOutput(
            refund_request_id=refund_uuid,
            tenant_slug=ctx.tenant_slug,
            order_number=order_number,
            amount_cents=amount_cents,
            amount_usd=round(amount_cents / 100.0, 2),
            currency=currency,
            status="settled",
            n8n_execution_id=execution_id,
            payout_reference=str(payout_ref) if payout_ref else None,
            attempts_used=attempts_used,
            idempotency_key=payload.idempotency_key,
            idempotent_replay=False,
            webhook_response=webhook_resp,
        )

        # Step C: Commit settlement state + idempotency key + audit log atomically
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                UPDATE refund_requests
                SET status = 'settled',
                    n8n_execution_id = %s,
                    updated_at = NOW()
                WHERE id = %s AND tenant_id = %s
                """,
                (execution_id, refund_uuid, tenant_id),
            )
            await cur.execute(
                """
                UPDATE orders
                SET status = 'refunded'
                WHERE id = %s AND tenant_id = %s
                """,
                (order_id, tenant_id),
            )
            await cur.execute(
                """
                INSERT INTO idempotency_keys (
                    idempotency_key, tenant_id, operation, response_json
                )
                VALUES (%s, %s, %s, %s::jsonb)
                ON CONFLICT (tenant_id, operation, idempotency_key) DO NOTHING
                """,
                (payload.idempotency_key, tenant_id, op_name, output.model_dump_json()),
            )
            await self._write_audit(
                cur,
                tenant_id=tenant_id,
                actor_user_id=actor_user_id,
                action="mcp.trigger_n8n_refund_flow.settled",
                resource_type="refund_request",
                resource_id=refund_uuid,
                payload={
                    "order_number": order_number,
                    "amount_cents": amount_cents,
                    "n8n_execution_id": execution_id,
                    "payout_reference": output.payout_reference,
                    "attempts_used": attempts_used,
                    "idempotency_key": payload.idempotency_key,
                    "role": ctx.role.value,
                },
            )
            await conn.commit()

        return output
