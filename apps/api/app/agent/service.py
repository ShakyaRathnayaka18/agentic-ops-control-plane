"""High-level AgentService managing Postgres checkpointer, SSE streaming, and HITL resume."""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any

from fastapi import HTTPException, status
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.agent.graph import AgentState, build_agent_graph
from app.agent.llm import AgentLLMClient, GeminiAgentLLMClient
from app.agent.mcp_client import MCPClientProtocol, MCPHttpClient
from app.agent.observability import LangfuseTracer, RunTrace
from app.agent.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    CitationItem,
    HitlDecisionRequest,
    HitlDecisionResponse,
    PendingApprovalQueueItem,
    PendingRefundCard,
    RunStateResponse,
    ToolCallTrace,
)
from app.auth import ROLE_MAX_REFUND_APPROVAL_CENTS, RequestContext, Role
from app.config import Settings
from app.db import Database
from app.rag.service import RAGService

logger = logging.getLogger(__name__)


def _sse_event(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, default=str)}\n\n"


def _chunk_text_for_stream(text: str, words_per_chunk: int = 8) -> list[str]:
    words = text.split(" ")
    if not words:
        return []
    chunks: list[str] = []
    for i in range(0, len(words), words_per_chunk):
        piece = " ".join(words[i : i + words_per_chunk])
        if i + words_per_chunk < len(words):
            piece += " "
        chunks.append(piece)
    return chunks


class AgentService:
    """Coordinates LangGraph execution, Postgres checkpointing, SSE streaming, and HITL."""

    def __init__(
        self,
        *,
        db: Database | None,
        rag_service: RAGService | None,
        settings: Settings,
        llm_client: AgentLLMClient | None = None,
        mcp_client: MCPClientProtocol | None = None,
    ) -> None:
        self._db = db
        self._rag = rag_service
        self._settings = settings
        self._llm: AgentLLMClient = llm_client or GeminiAgentLLMClient(settings)
        self._mcp: MCPClientProtocol = mcp_client or MCPHttpClient(settings)
        self._langfuse = LangfuseTracer(settings)

        self._checkpoint_pool: AsyncConnectionPool | None = None
        self._checkpointer: Any = None
        self._graph: Any = None

    async def startup(self) -> None:
        """Initialize Postgres checkpointer tables (or MemorySaver when DB is disabled)."""
        if self._db is not None and self._db.pool is not None:
            self._checkpoint_pool = AsyncConnectionPool(
                conninfo=self._settings.database_url,
                min_size=1,
                max_size=5,
                kwargs={
                    "autocommit": True,
                    "prepare_threshold": 0,
                    "row_factory": dict_row,
                },
                open=False,
            )
            await self._checkpoint_pool.open(wait=True)
            self._checkpointer = AsyncPostgresSaver(self._checkpoint_pool)
            await self._checkpointer.setup()
            logger.info("LangGraph AsyncPostgresSaver initialized and schema verified.")
        else:
            self._checkpointer = MemorySaver()
            logger.info("LangGraph MemorySaver initialized (init_db=False mode).")

        self._graph = build_agent_graph(
            db=self._db,
            rag_service=self._rag,
            llm_client=self._llm,
            mcp_client=self._mcp,
            checkpointer=self._checkpointer,
        )

    async def shutdown(self) -> None:
        if self._checkpoint_pool is not None:
            await self._checkpoint_pool.close()
            self._checkpoint_pool = None
            logger.info("LangGraph checkpointer Postgres pool closed.")

    def _require_graph(self):
        if self._graph is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Agent workflow is not initialized.",
            )
        return self._graph

    def _build_initial_state(
        self, ctx: RequestContext, req: AgentRunRequest, thread_id: str
    ) -> AgentState:
        return {
            "thread_id": thread_id,
            "tenant_slug": ctx.tenant_slug,
            "user_email": ctx.user_email,
            "role": ctx.role.value,
            "allowed_access_levels": ctx.allowed_access_levels,
            "use_reranker": req.use_reranker,
            "top_k": req.top_k,
            "user_message": req.message,
        }

    # -------------------------------------------------------------------------
    # Synchronous JSON Run
    # -------------------------------------------------------------------------
    async def run(self, ctx: RequestContext, req: AgentRunRequest) -> AgentRunResponse:
        graph = self._require_graph()
        thread_id = req.thread_id or f"run-{uuid.uuid4().hex[:12]}"
        trace = RunTrace(
            thread_id=thread_id,
            tenant_slug=ctx.tenant_slug,
            role=ctx.role.value,
            model=self._llm.model_name,
        )
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = self._build_initial_state(ctx, req, thread_id)

        result = await graph.ainvoke(initial_state, config=config)
        interrupts = result.get("__interrupt__") or []
        pending_card: PendingRefundCard | None = None
        run_status = result.get("status", "completed")

        if interrupts:
            raw_payload = getattr(interrupts[0], "value", interrupts[0])
            if isinstance(raw_payload, dict):
                pending_card = PendingRefundCard.model_validate(raw_payload)
                run_status = "interrupted_hitl"
        elif result.get("pending_refund") and run_status == "interrupted_hitl":
            pending_card = PendingRefundCard.model_validate(result["pending_refund"])

        trace.record_usage(
            int(result.get("input_tokens", 0) or 0),
            int(result.get("output_tokens", 0) or 0),
        )
        if result.get("retrieval_latency_ms"):
            trace.add_span("hybrid_rag", float(result["retrieval_latency_ms"]))
        for tc in result.get("tool_calls", []):
            trace.add_span(f"tool:{tc['tool_name']}", float(tc.get("latency_ms", 0.0)))

        self._langfuse.flush_run(
            trace,
            user_email=ctx.user_email,
            redacted_input=str(result.get("redacted_message", req.message)),
            output_text=str(result.get("final_answer", "")),
            status=run_status,
        )

        return AgentRunResponse(
            thread_id=thread_id,
            tenant_slug=ctx.tenant_slug,
            role=ctx.role.value,
            status=run_status,
            answer=str(result.get("final_answer", "")),
            pii_redacted=list(result.get("pii_redacted", [])),
            guardrail_blocked=bool(result.get("guardrail_blocked", False)),
            citations=[CitationItem.model_validate(c) for c in result.get("citations", [])],
            tool_calls=[ToolCallTrace.model_validate(t) for t in result.get("tool_calls", [])],
            pending_approval=pending_card,
            metrics=trace.summary(),
        )

    # -------------------------------------------------------------------------
    # Server-Sent Events (SSE) Streaming Run
    # -------------------------------------------------------------------------
    async def stream_sse(
        self, ctx: RequestContext, req: AgentRunRequest
    ) -> AsyncIterator[str]:
        graph = self._require_graph()
        thread_id = req.thread_id or f"run-{uuid.uuid4().hex[:12]}"
        trace = RunTrace(
            thread_id=thread_id,
            tenant_slug=ctx.tenant_slug,
            role=ctx.role.value,
            model=self._llm.model_name,
        )
        config = {"configurable": {"thread_id": thread_id}}
        initial_state = self._build_initial_state(ctx, req, thread_id)

        yield _sse_event(
            "run_started",
            {
                "thread_id": thread_id,
                "tenant_slug": ctx.tenant_slug,
                "role": ctx.role.value,
                "allowed_access_levels": ctx.allowed_access_levels,
                "model": self._llm.model_name,
            },
        )

        final_answer = ""
        final_status = "completed"
        redacted_input = req.message

        try:
            async for update in graph.astream(initial_state, config=config, stream_mode="updates"):
                if not isinstance(update, dict):
                    continue

                if "guardrail" in update:
                    g = update["guardrail"]
                    redacted_input = str(g.get("redacted_message", req.message))
                    yield _sse_event(
                        "guardrail",
                        {
                            "blocked": bool(g.get("guardrail_blocked", False)),
                            "category": g.get("guardrail_category"),
                            "reason": g.get("guardrail_reason"),
                            "pii_redacted": g.get("pii_redacted", []),
                        },
                    )
                    if g.get("guardrail_blocked"):
                        final_status = "blocked"
                        final_answer = str(g.get("final_answer", ""))

                if "retrieve_policy" in update:
                    r = update["retrieve_policy"]
                    lat = float(r.get("retrieval_latency_ms", 0.0))
                    trace.add_span("hybrid_rag", lat, {"citations": len(r.get("citations", []))})
                    yield _sse_event(
                        "retrieval",
                        {
                            "latency_ms": lat,
                            "allowed_access_levels": ctx.allowed_access_levels,
                            "citations": r.get("citations", []),
                        },
                    )

                if "agent_reason" in update:
                    a = update["agent_reason"]
                    trace.record_usage(
                        int(a.get("input_tokens", 0) or 0),
                        int(a.get("output_tokens", 0) or 0),
                    )
                    for tc in a.get("tool_calls", []):
                        trace.add_span(f"tool:{tc['tool_name']}", float(tc.get("latency_ms", 0.0)))
                        yield _sse_event(
                            "tool_call",
                            {"tool_name": tc["tool_name"], "arguments": tc["arguments"]},
                        )
                        yield _sse_event(
                            "tool_result",
                            {
                                "tool_name": tc["tool_name"],
                                "is_error": tc["is_error"],
                                "result": tc["result"],
                                "latency_ms": tc["latency_ms"],
                            },
                        )
                    final_answer = str(a.get("final_answer", ""))
                    final_status = str(a.get("status", "completed"))

                if "__interrupt__" in update:
                    raw_intr = update["__interrupt__"]
                    intr_item = raw_intr[0] if isinstance(raw_intr, (list, tuple)) else raw_intr
                    payload = getattr(intr_item, "value", intr_item)
                    final_status = "interrupted_hitl"
                    yield _sse_event("hitl_interrupt", payload if isinstance(payload, dict) else {})

            # Stream final answer tokens smoothly for UI rendering
            for piece in _chunk_text_for_stream(final_answer):
                yield _sse_event("token", {"text": piece})

            self._langfuse.flush_run(
                trace,
                user_email=ctx.user_email,
                redacted_input=redacted_input,
                output_text=final_answer,
                status=final_status,
            )

            metrics = trace.summary()
            yield _sse_event("metrics", metrics)
            yield _sse_event(
                "done",
                {
                    "thread_id": thread_id,
                    "status": final_status,
                    "answer": final_answer,
                },
            )
        except Exception as exc:
            logger.exception("SSE agent run failed for thread %s", thread_id)
            yield _sse_event("error", {"thread_id": thread_id, "message": str(exc)})

    # -------------------------------------------------------------------------
    # HITL State Inspection, Approval Queue, Approve & Reject Endpoints
    # -------------------------------------------------------------------------
    async def _load_thread_pending_refund(
        self, ctx: RequestContext, thread_id: str
    ) -> dict[str, Any]:
        graph = self._require_graph()
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await graph.aget_state(config)
        values = getattr(snapshot, "values", None) or {}
        if not values:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run thread '{thread_id}' not found.",
            )
        # Strict cross-tenant isolation on checkpointed threads
        if values.get("tenant_slug") != ctx.tenant_slug:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run thread '{thread_id}' not found in tenant '{ctx.tenant_slug}'.",
            )
        pending = values.get("pending_refund")
        next_nodes = getattr(snapshot, "next", ()) or ()
        if not pending or "hitl_approval" not in next_nodes:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Run thread '{thread_id}' is not waiting for HITL approval.",
            )
        return dict(pending)

    async def get_run_state(self, ctx: RequestContext, thread_id: str) -> RunStateResponse:
        graph = self._require_graph()
        snapshot = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        values = getattr(snapshot, "values", None) or {}
        if not values or values.get("tenant_slug") != ctx.tenant_slug:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Run thread '{thread_id}' not found.",
            )
        next_nodes = getattr(snapshot, "next", ()) or ()
        pending = values.get("pending_refund")
        is_paused = bool(pending and "hitl_approval" in next_nodes)
        run_status = "interrupted_hitl" if is_paused else values.get("status", "completed")
        return RunStateResponse(
            thread_id=thread_id,
            tenant_slug=ctx.tenant_slug,
            status=run_status,
            answer=str(values.get("final_answer", "")),
            pending_approval=PendingRefundCard.model_validate(pending) if is_paused else None,
            citations=[CitationItem.model_validate(c) for c in values.get("citations", [])],
            tool_calls=[ToolCallTrace.model_validate(t) for t in values.get("tool_calls", [])],
        )

    async def list_pending_approvals(
        self, ctx: RequestContext
    ) -> list[PendingApprovalQueueItem]:
        if self._db is None or self._db.pool is None:
            return []

        async with self._db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT id FROM tenants WHERE slug = %s", (ctx.tenant_slug,))
            t_row = await cur.fetchone()
            if not t_row:
                return []
            tenant_id = t_row[0]

            await cur.execute(
                """
                SELECT
                    rr.id,
                    rr.thread_id,
                    o.order_number,
                    c.name AS customer_name,
                    c.tier AS customer_tier,
                    rr.amount_cents,
                    rr.currency,
                    rr.policy_code,
                    rr.reason,
                    rr.status,
                    req_u.email AS requested_by_email,
                    rr.created_at
                FROM refund_requests rr
                JOIN orders o ON o.id = rr.order_id
                JOIN customers c ON c.id = o.customer_id
                LEFT JOIN users req_u ON req_u.id = rr.requested_by_user_id
                WHERE rr.tenant_id = %s
                  AND rr.status = 'pending_approval'
                ORDER BY rr.created_at DESC
                """,
                (tenant_id,),
            )
            rows = await cur.fetchall()

        mgr_cap = ROLE_MAX_REFUND_APPROVAL_CENTS[Role.SUPPORT_MANAGER]
        items: list[PendingApprovalQueueItem] = []
        for r in rows:
            amount_cents = int(r[5])
            req_role = "finance_admin" if amount_cents > mgr_cap else "support_manager"
            items.append(
                PendingApprovalQueueItem(
                    refund_request_id=str(r[0]),
                    thread_id=r[1],
                    order_number=str(r[2]),
                    customer_name=str(r[3]),
                    customer_tier=str(r[4]),
                    amount_cents=amount_cents,
                    amount_usd=round(amount_cents / 100.0, 2),
                    currency=str(r[6]),
                    policy_code=r[7],
                    reason=str(r[8]),
                    status=str(r[9]),
                    requested_by_email=r[10],
                    required_role=req_role,
                    can_approve_with_current_role=ctx.can_approve_refund(amount_cents),
                    created_at=r[11],
                )
            )
        return items

    async def approve_run(
        self,
        ctx: RequestContext,
        thread_id: str,
        req: HitlDecisionRequest,
    ) -> HitlDecisionResponse:
        pending = await self._load_thread_pending_refund(ctx, thread_id)
        amount_cents = int(pending["amount_cents"])
        refund_id = str(pending["refund_request_id"])

        # Deterministic RBAC role-cap enforcement BEFORE touching DB or resuming LangGraph
        if not ctx.can_approve_refund(amount_cents):
            if ctx.role == Role.SUPPORT_AGENT:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Role 'support_agent' cannot approve refunds. Requires 'support_manager' or 'finance_admin'.",
                )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Refund amount ${amount_cents / 100:.2f} exceeds role '{ctx.role.value}' "
                    f"approval limit (${ctx.max_refund_approval_cents / 100:.2f}). "
                    "Requires 'finance_admin' approval."
                ),
            )

        # Record human approval in Postgres so MCP server can verify approver & status
        if self._db is not None and self._db.pool is not None:
            async with self._db.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT id FROM tenants WHERE slug = %s", (ctx.tenant_slug,))
                tenant_id = (await cur.fetchone())[0]
                await cur.execute(
                    "SELECT id FROM users WHERE tenant_id = %s AND email = %s",
                    (tenant_id, ctx.user_email),
                )
                u_row = await cur.fetchone()
                if not u_row:
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"Approver '{ctx.user_email}' not registered in tenant '{ctx.tenant_slug}'.",
                    )
                approver_id = u_row[0]
                await cur.execute(
                    """
                    UPDATE refund_requests
                    SET status = 'approved',
                        approved_by_user_id = %s,
                        updated_at = NOW()
                    WHERE id = %s AND tenant_id = %s AND status = 'pending_approval'
                    """,
                    (approver_id, refund_id, tenant_id),
                )
                await cur.execute(
                    """
                    INSERT INTO audit_logs (
                        tenant_id, actor_user_id, action, resource_type, resource_id, payload
                    )
                    VALUES (%s, %s, 'hitl.refund_approved', 'refund_request', %s, %s::jsonb)
                    """,
                    (
                        tenant_id,
                        approver_id,
                        refund_id,
                        json.dumps(
                            {
                                "thread_id": thread_id,
                                "amount_cents": amount_cents,
                                "role": ctx.role.value,
                                "reason": req.reason,
                            }
                        ),
                    ),
                )
                await conn.commit()

        # Resume LangGraph interrupt -> triggers MCP `trigger_n8n_refund_flow`
        graph = self._require_graph()
        resumed = await graph.ainvoke(
            Command(
                resume={
                    "decision": "approved",
                    "reviewer_email": ctx.user_email,
                    "reviewer_role": ctx.role.value,
                    "reason": req.reason,
                }
            ),
            config={"configurable": {"thread_id": thread_id}},
        )
        hitl = resumed.get("hitl_result") or {}
        return HitlDecisionResponse(
            thread_id=thread_id,
            refund_request_id=refund_id,
            order_number=str(pending["order_number"]),
            amount_cents=amount_cents,
            amount_usd=round(amount_cents / 100.0, 2),
            decision="approved",
            status=hitl.get("status", "failed"),
            reviewed_by_email=ctx.user_email,
            reviewed_by_role=ctx.role.value,
            n8n_execution_id=hitl.get("n8n_execution_id"),
            payout_reference=hitl.get("payout_reference"),
            answer=str(resumed.get("final_answer", "")),
            settlement_receipt=hitl.get("settlement_receipt"),
        )

    async def reject_run(
        self,
        ctx: RequestContext,
        thread_id: str,
        req: HitlDecisionRequest,
    ) -> HitlDecisionResponse:
        pending = await self._load_thread_pending_refund(ctx, thread_id)
        amount_cents = int(pending["amount_cents"])
        refund_id = str(pending["refund_request_id"])

        if ctx.role == Role.SUPPORT_AGENT:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Role 'support_agent' cannot approve or reject refund requests.",
            )

        if self._db is not None and self._db.pool is not None:
            async with self._db.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT id FROM tenants WHERE slug = %s", (ctx.tenant_slug,))
                tenant_id = (await cur.fetchone())[0]
                await cur.execute(
                    "SELECT id FROM users WHERE tenant_id = %s AND email = %s",
                    (tenant_id, ctx.user_email),
                )
                u_row = await cur.fetchone()
                reviewer_id = u_row[0] if u_row else None
                await cur.execute(
                    """
                    UPDATE refund_requests
                    SET status = 'rejected',
                        rejection_reason = %s,
                        updated_at = NOW()
                    WHERE id = %s AND tenant_id = %s AND status = 'pending_approval'
                    """,
                    (req.reason or "Rejected by reviewer", refund_id, tenant_id),
                )
                await cur.execute(
                    """
                    INSERT INTO audit_logs (
                        tenant_id, actor_user_id, action, resource_type, resource_id, payload
                    )
                    VALUES (%s, %s, 'hitl.refund_rejected', 'refund_request', %s, %s::jsonb)
                    """,
                    (
                        tenant_id,
                        reviewer_id,
                        refund_id,
                        json.dumps(
                            {
                                "thread_id": thread_id,
                                "amount_cents": amount_cents,
                                "role": ctx.role.value,
                                "reason": req.reason,
                            }
                        ),
                    ),
                )
                await conn.commit()

        graph = self._require_graph()
        resumed = await graph.ainvoke(
            Command(
                resume={
                    "decision": "rejected",
                    "reviewer_email": ctx.user_email,
                    "reviewer_role": ctx.role.value,
                    "reason": req.reason,
                }
            ),
            config={"configurable": {"thread_id": thread_id}},
        )
        return HitlDecisionResponse(
            thread_id=thread_id,
            refund_request_id=refund_id,
            order_number=str(pending["order_number"]),
            amount_cents=amount_cents,
            amount_usd=round(amount_cents / 100.0, 2),
            decision="rejected",
            status="rejected",
            reviewed_by_email=ctx.user_email,
            reviewed_by_role=ctx.role.value,
            answer=str(resumed.get("final_answer", "")),
        )
