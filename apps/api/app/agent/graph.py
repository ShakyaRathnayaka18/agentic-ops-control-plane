"""LangGraph stateful workflow with RBAC Hybrid RAG, MCP tool calling, and HITL interrupt()."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from app.agent.guardrails import check_prompt_injection, redact_payload, redact_pii
from app.agent.llm import AgentLLMClient
from app.agent.mcp_client import MCPClientProtocol
from app.auth import ROLE_MAX_REFUND_APPROVAL_CENTS, RequestContext, Role
from app.db import Database
from app.rag.schemas import RagSearchRequest
from app.rag.service import RAGService


class AgentState(TypedDict, total=False):
    # Identity & request context (always server-bound, never LLM-writable)
    thread_id: str
    tenant_slug: str
    user_email: str
    role: str
    allowed_access_levels: list[str]
    use_reranker: bool
    top_k: int

    # Input & guardrails
    user_message: str
    redacted_message: str
    pii_redacted: list[str]
    guardrail_blocked: bool
    guardrail_category: str | None
    guardrail_reason: str | None

    # Retrieval & tool traces
    retrieved_chunks: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    formatted_policy_context: str
    retrieval_latency_ms: float
    tool_calls: list[dict[str, Any]]

    # HITL pause / resume state
    pending_refund: dict[str, Any] | None
    hitl_result: dict[str, Any] | None

    # Outputs & telemetry
    status: Literal["completed", "interrupted_hitl", "blocked"]
    final_answer: str
    input_tokens: int
    output_tokens: int


_SYSTEM_PROMPT_TEMPLATE = """You are the Agentic Ops Customer Support & Refund Triage Assistant for tenant `{tenant_slug}`.
The authenticated operator using this console has role `{role}` (permitted policy access levels: {access_levels}).

STRICT OPERATING RULES:
1. Ground every policy statement ONLY in the RETRIEVED POLICY CONTEXT below and cite inline using the exact bracket tag (e.g., [acme-public-refund-policy § 2. Duplicate Charge Guarantee (ERR-DUP-CHG)]).
2. Never invent or disclose policy rules that are not present in your retrieved policy context. If an operator asks for restricted manager/finance rules not in your retrieved context, clearly state that those rules are outside your current role's access scope.
3. Mandatory verification sequence before proposing any refund:
   - Call `lookup_order` and `check_payment_status` to confirm exact order status, purchase age, line items, and dispute status.
4. DISPUTED ORDERS (`status = 'disputed'`):
   - NEVER call `propose_refund_request` on a disputed order.
   - Instead, call `create_support_ticket` with priority `P2` and subject starting with `CHARGEBACK-REVIEW`, and explain why standard refunding is blocked to prevent double-debiting.
5. ELIGIBLE REFUNDS:
   - Never promise an instant cash payout. All cash refunds require Human-in-the-Loop (HITL) approval (`support_manager` up to $500.00; `finance_admin` over $500.00).
   - Call `propose_refund_request` with the exact verified `order_number`, `amount_cents`, `reason`, and `policy_code`. That will pause execution and queue the request for human approval.
6. Be concise, structured, accurate, and cite exact policy sections.

RETRIEVED POLICY CONTEXT:
{policy_context}
"""


def build_agent_graph(
    *,
    db: Database | None,
    rag_service: RAGService | None,
    llm_client: AgentLLMClient,
    mcp_client: MCPClientProtocol,
    checkpointer: Any,
):
    """Build and compile the stateful LangGraph workflow with Postgres/Memory checkpointing."""

    async def _write_audit_safe(
        tenant_slug: str,
        user_email: str,
        action: str,
        resource_type: str,
        resource_id: str,
        payload: dict[str, Any],
    ) -> None:
        if db is None or db.pool is None:
            return
        try:
            async with db.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT id FROM tenants WHERE slug = %s", (tenant_slug,))
                t_row = await cur.fetchone()
                if not t_row:
                    return
                tenant_id = t_row[0]
                await cur.execute(
                    "SELECT id FROM users WHERE tenant_id = %s AND email = %s",
                    (tenant_id, user_email),
                )
                u_row = await cur.fetchone()
                actor_id = u_row[0] if u_row else None
                await cur.execute(
                    """
                    INSERT INTO audit_logs (
                        tenant_id, actor_user_id, action, resource_type, resource_id, payload
                    )
                    VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                    """,
                    (
                        tenant_id,
                        actor_id,
                        action,
                        resource_type,
                        resource_id,
                        json.dumps(redact_payload(payload)),
                    ),
                )
                await conn.commit()
        except Exception:  # noqa: BLE001
            # Never crash agent response due to non-critical audit failure
            return

    async def _create_pending_refund_request(
        ctx: RequestContext,
        *,
        thread_id: str,
        order_number: str,
        amount_cents: int,
        reason: str,
        policy_code: str,
    ) -> tuple[bool, dict[str, Any]]:
        """Persist a `pending_approval` refund request (deterministically blocking disputed orders)."""
        order_num = order_number.strip().upper()
        if amount_cents <= 0:
            return True, {"error": "ERR_INVALID_AMOUNT", "message": "amount_cents must be > 0."}

        required_role: Literal["support_manager", "finance_admin"] = (
            "finance_admin"
            if amount_cents > ROLE_MAX_REFUND_APPROVAL_CENTS[Role.SUPPORT_MANAGER]
            else "support_manager"
        )
        idemp_key = f"hitl-{thread_id}-{order_num}"

        # Offline unit-test mode without Postgres pool
        if db is None or db.pool is None:
            refund_id = str(uuid.uuid4())
            return False, {
                "thread_id": thread_id,
                "refund_request_id": refund_id,
                "order_number": order_num,
                "amount_cents": amount_cents,
                "amount_usd": round(amount_cents / 100.0, 2),
                "currency": "USD",
                "policy_code": policy_code,
                "reason": reason,
                "required_role": required_role,
                "idempotency_key": idemp_key,
                "status": "pending_approval",
            }

        async with db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT id FROM tenants WHERE slug = %s", (ctx.tenant_slug,))
            t_row = await cur.fetchone()
            if not t_row:
                return True, {
                    "error": "ERR_TENANT_NOT_FOUND",
                    "message": f"Tenant '{ctx.tenant_slug}' not found.",
                }
            tenant_id = t_row[0]

            await cur.execute(
                "SELECT id FROM users WHERE tenant_id = %s AND email = %s",
                (tenant_id, ctx.user_email),
            )
            u_row = await cur.fetchone()
            requester_id = u_row[0] if u_row else None

            await cur.execute(
                """
                SELECT id, status, currency
                FROM orders
                WHERE tenant_id = %s AND order_number = %s
                """,
                (tenant_id, order_num),
            )
            order_row = await cur.fetchone()
            if not order_row:
                return True, {
                    "error": "ERR_ORDER_NOT_FOUND",
                    "message": f"Order '{order_num}' was not found for tenant '{ctx.tenant_slug}'.",
                }

            order_id, order_status, currency = order_row[0], str(order_row[1]), str(order_row[2])

            # Deterministic disputed-order hard block
            if order_status == "disputed":
                return True, {
                    "error": "ERR_ORDER_DISPUTED",
                    "message": (
                        f"Order '{order_num}' has an active bank chargeback (status='disputed'). "
                        "Refund proposals are deterministically blocked; open a P2 "
                        "CHARGEBACK-REVIEW support ticket instead."
                    ),
                }

            if order_status == "refunded":
                return True, {
                    "error": "ERR_ORDER_ALREADY_REFUNDED",
                    "message": f"Order '{order_num}' has already been refunded.",
                }

            await cur.execute(
                """
                INSERT INTO refund_requests (
                    tenant_id, order_id, amount_cents, currency, reason, policy_code,
                    status, requested_by_user_id, thread_id, idempotency_key
                )
                VALUES (%s, %s, %s, %s, %s, %s, 'pending_approval', %s, %s, %s)
                ON CONFLICT (tenant_id, idempotency_key) DO UPDATE SET
                    amount_cents = EXCLUDED.amount_cents,
                    reason = EXCLUDED.reason,
                    policy_code = EXCLUDED.policy_code,
                    updated_at = NOW()
                RETURNING id, status
                """,
                (
                    tenant_id,
                    order_id,
                    amount_cents,
                    currency,
                    reason,
                    policy_code,
                    requester_id,
                    thread_id,
                    idemp_key,
                ),
            )
            rr_row = await cur.fetchone()
            refund_id = str(rr_row[0])
            rr_status = str(rr_row[1])

            await cur.execute(
                """
                INSERT INTO audit_logs (
                    tenant_id, actor_user_id, action, resource_type, resource_id, payload
                )
                VALUES (%s, %s, 'agent.refund_proposed', 'refund_request', %s, %s::jsonb)
                """,
                (
                    tenant_id,
                    requester_id,
                    refund_id,
                    json.dumps(
                        {
                            "thread_id": thread_id,
                            "order_number": order_num,
                            "amount_cents": amount_cents,
                            "policy_code": policy_code,
                            "required_role": required_role,
                        }
                    ),
                ),
            )
            await conn.commit()

        return False, {
            "thread_id": thread_id,
            "refund_request_id": refund_id,
            "order_number": order_num,
            "amount_cents": amount_cents,
            "amount_usd": round(amount_cents / 100.0, 2),
            "currency": currency,
            "policy_code": policy_code,
            "reason": reason,
            "required_role": required_role,
            "idempotency_key": idemp_key,
            "status": rr_status,
        }

    # -------------------------------------------------------------------------
    # Node 1: Guardrails (PII redaction + prompt-injection defense)
    # -------------------------------------------------------------------------
    async def guardrail_node(state: AgentState) -> dict[str, Any]:
        raw_msg = state["user_message"]
        redacted, pii_found = redact_pii(raw_msg)
        verdict = check_prompt_injection(raw_msg)

        if verdict.blocked:
            await _write_audit_safe(
                state["tenant_slug"],
                state["user_email"],
                action="agent.guardrail_blocked",
                resource_type="agent_run",
                resource_id=state["thread_id"],
                payload={
                    "category": verdict.category,
                    "rule": verdict.matched_rule,
                    "pii_redacted": pii_found,
                },
            )
            return {
                "redacted_message": redacted,
                "pii_redacted": pii_found,
                "guardrail_blocked": True,
                "guardrail_category": verdict.category,
                "guardrail_reason": verdict.reason,
                "status": "blocked",
                "final_answer": verdict.reason or "Request blocked by security guardrail.",
                "citations": [],
                "tool_calls": [],
                "input_tokens": 0,
                "output_tokens": 0,
            }

        return {
            "redacted_message": redacted,
            "pii_redacted": pii_found,
            "guardrail_blocked": False,
            "guardrail_category": None,
            "guardrail_reason": None,
        }

    def route_after_guardrail(state: AgentState) -> Literal["retrieve_policy", "__end__"]:
        if state.get("guardrail_blocked"):
            return END
        return "retrieve_policy"

    # -------------------------------------------------------------------------
    # Node 2: Permission-Aware Hybrid RAG Policy Retrieval
    # -------------------------------------------------------------------------
    async def retrieve_policy_node(state: AgentState) -> dict[str, Any]:
        if rag_service is None:
            return {
                "retrieved_chunks": [],
                "citations": [],
                "formatted_policy_context": "(No policy knowledge base connected.)",
                "retrieval_latency_ms": 0.0,
            }

        ctx = RequestContext(
            tenant_slug=state["tenant_slug"],
            user_email=state["user_email"],
            role=Role(state["role"]),
        )
        res = await rag_service.search(
            ctx,
            RagSearchRequest(
                query=state["redacted_message"],
                top_k=state.get("top_k", 4),
                mode="hybrid",
                use_reranker=state.get("use_reranker", False),
            ),
        )

        citations = [
            {
                "doc_key": r.doc_key,
                "title": r.title,
                "section_heading": r.section_heading,
                "access_level": r.access_level.value,
                "citation": r.citation,
                "score": r.final_score,
            }
            for r in res.results
        ]
        chunks = [r.model_dump(mode="json") for r in res.results]
        return {
            "retrieved_chunks": chunks,
            "citations": citations,
            "formatted_policy_context": res.formatted_context or "(No matching policy chunks.)",
            "retrieval_latency_ms": res.latency_ms,
        }

    # -------------------------------------------------------------------------
    # Node 3: Gemini Reasoning & MCP Tool-Calling Loop
    # -------------------------------------------------------------------------
    async def agent_reason_node(state: AgentState) -> dict[str, Any]:
        ctx = RequestContext(
            tenant_slug=state["tenant_slug"],
            user_email=state["user_email"],
            role=Role(state["role"]),
        )
        system_instruction = _SYSTEM_PROMPT_TEMPLATE.format(
            tenant_slug=ctx.tenant_slug,
            role=ctx.role.value,
            access_levels=", ".join(ctx.allowed_access_levels),
            policy_context=state.get("formatted_policy_context", "(None)"),
        )

        messages: list[dict[str, Any]] = [
            {"kind": "user", "text": state["redacted_message"]}
        ]
        tool_traces: list[dict[str, Any]] = []
        pending_refund: dict[str, Any] | None = None
        total_in = 0
        total_out = 0
        final_text = ""

        max_rounds = 5
        for round_idx in range(max_rounds):
            turn = await llm_client.generate_turn(
                system_instruction=system_instruction,
                messages=messages,
            )
            total_in += turn.input_tokens
            total_out += turn.output_tokens

            if not turn.function_calls:
                final_text = turn.text
                break

            messages.append({"kind": "model_raw", "raw_content": turn.raw_content})
            tool_resp_items: list[dict[str, Any]] = []

            for call_idx, fc in enumerate(turn.function_calls):
                started = time.perf_counter()
                name = fc.name
                args = dict(fc.arguments)

                if name in ("lookup_order", "check_payment_status"):
                    mcp_res = await mcp_client.call_tool(ctx, name, args)
                    is_err = mcp_res.is_error
                    res_payload = mcp_res.result
                    latency_ms = mcp_res.latency_ms
                elif name == "create_support_ticket":
                    # Auto-attach deterministic per-thread idempotency key
                    ticket_args = dict(args)
                    ticket_args.setdefault(
                        "idempotency_key",
                        f"tkt-{state['thread_id']}-{round_idx}-{call_idx}",
                    )
                    mcp_res = await mcp_client.call_tool(ctx, name, ticket_args)
                    is_err = mcp_res.is_error
                    res_payload = mcp_res.result
                    latency_ms = mcp_res.latency_ms
                elif name == "propose_refund_request":
                    is_err, res_payload = await _create_pending_refund_request(
                        ctx,
                        thread_id=state["thread_id"],
                        order_number=str(args.get("order_number", "")),
                        amount_cents=int(args.get("amount_cents", 0)),
                        reason=str(args.get("reason", "Refund requested")),
                        policy_code=str(args.get("policy_code", "POL-14D-STD")),
                    )
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                    if not is_err:
                        pending_refund = res_payload
                else:
                    is_err = True
                    res_payload = {"error": "ERR_UNKNOWN_TOOL", "message": f"Unknown tool '{name}'."}
                    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

                tool_traces.append(
                    {
                        "tool_name": name,
                        "arguments": redact_payload(args),
                        "is_error": is_err,
                        "result": redact_payload(res_payload),
                        "latency_ms": latency_ms,
                    }
                )
                tool_resp_items.append({"name": name, "result": res_payload, "is_error": is_err})

            messages.append({"kind": "tool_results", "items": tool_resp_items})

            # Once a refund request is proposed & persisted, stop tool loop and enter HITL interrupt
            if pending_refund is not None:
                # Let Gemini produce a clear pre-approval summary if it didn't emit text already
                if not turn.text:
                    summary_turn = await llm_client.generate_turn(
                        system_instruction=system_instruction,
                        messages=messages,
                    )
                    total_in += summary_turn.input_tokens
                    total_out += summary_turn.output_tokens
                    final_text = summary_turn.text or (
                        f"Refund request `{pending_refund['refund_request_id']}` for order "
                        f"`{pending_refund['order_number']}` (${pending_refund['amount_usd']:.2f}) "
                        f"has been queued and paused for `{pending_refund['required_role']}` approval."
                    )
                else:
                    final_text = turn.text
                break

        if not final_text:
            final_text = "I have completed checking the policies and order records."

        return {
            "tool_calls": tool_traces,
            "pending_refund": pending_refund,
            "final_answer": final_text,
            "status": "interrupted_hitl" if pending_refund is not None else "completed",
            "input_tokens": total_in,
            "output_tokens": total_out,
        }

    def route_after_agent(state: AgentState) -> Literal["hitl_approval", "__end__"]:
        if state.get("pending_refund") is not None:
            return "hitl_approval"
        return END

    # -------------------------------------------------------------------------
    # Node 4: Human-in-the-Loop (HITL) Interrupt Gate + Post-Approval MCP Settlement
    # -------------------------------------------------------------------------
    async def hitl_approval_node(state: AgentState) -> dict[str, Any]:
        pending = state.get("pending_refund")
        if not pending:
            return {"status": "completed"}

        # Hard LangGraph checkpoint interrupt: graph pauses here until human approves/rejects!
        human_decision: dict[str, Any] = interrupt(pending)

        decision = str(human_decision.get("decision", "rejected"))
        reviewer_email = str(human_decision.get("reviewer_email", state["user_email"]))
        reviewer_role = Role(str(human_decision.get("reviewer_role", state["role"])))
        decision_reason = human_decision.get("reason")

        if decision != "approved":
            rejection_msg = (
                f"Refund request `{pending['refund_request_id']}` for order "
                f"`{pending['order_number']}` (${pending['amount_usd']:.2f}) was **rejected** "
                f"by `{reviewer_email}` ({reviewer_role.value})."
            )
            if decision_reason:
                rejection_msg += f" Reason: {decision_reason}"
            return {
                "status": "completed",
                "hitl_result": {
                    "decision": "rejected",
                    "status": "rejected",
                    "reviewed_by_email": reviewer_email,
                    "reviewed_by_role": reviewer_role.value,
                    "reason": decision_reason,
                },
                "final_answer": rejection_msg,
            }

        # Approved -> execute settlement via MCP server under the REVIEWER'S authenticated role!
        reviewer_ctx = RequestContext(
            tenant_slug=state["tenant_slug"],
            user_email=reviewer_email,
            role=reviewer_role,
        )
        mcp_res = await mcp_client.call_tool(
            reviewer_ctx,
            "trigger_n8n_refund_flow",
            {
                "refund_request_id": pending["refund_request_id"],
                "idempotency_key": pending["idempotency_key"],
            },
        )

        existing_tools = list(state.get("tool_calls", []))
        existing_tools.append(
            {
                "tool_name": "trigger_n8n_refund_flow",
                "arguments": {
                    "refund_request_id": pending["refund_request_id"],
                    "idempotency_key": pending["idempotency_key"],
                },
                "is_error": mcp_res.is_error,
                "result": redact_payload(mcp_res.result),
                "latency_ms": mcp_res.latency_ms,
            }
        )

        if mcp_res.is_error:
            fail_msg = (
                f"Refund `{pending['refund_request_id']}` was approved by `{reviewer_email}`, "
                f"but n8n settlement failed: {mcp_res.result}"
            )
            return {
                "status": "completed",
                "tool_calls": existing_tools,
                "hitl_result": {
                    "decision": "approved",
                    "status": "failed",
                    "reviewed_by_email": reviewer_email,
                    "reviewed_by_role": reviewer_role.value,
                    "error": mcp_res.result,
                },
                "final_answer": fail_msg,
            }

        receipt = mcp_res.result if isinstance(mcp_res.result, dict) else {"raw": mcp_res.result}
        exec_id = receipt.get("n8n_execution_id")
        payout_ref = receipt.get("payout_reference")
        settled_msg = (
            f"Refund `{pending['refund_request_id']}` for order `{pending['order_number']}` "
            f"(${pending['amount_usd']:.2f} {pending.get('currency', 'USD')}) was **approved** "
            f"by `{reviewer_email}` ({reviewer_role.value}) and **settled via n8n** "
            f"(execution `{exec_id}`, payout reference `{payout_ref}`)."
        )
        return {
            "status": "completed",
            "tool_calls": existing_tools,
            "hitl_result": {
                "decision": "approved",
                "status": "settled",
                "reviewed_by_email": reviewer_email,
                "reviewed_by_role": reviewer_role.value,
                "n8n_execution_id": exec_id,
                "payout_reference": payout_ref,
                "settlement_receipt": receipt,
            },
            "final_answer": settled_msg,
        }

    # Assemble StateGraph
    builder = StateGraph(AgentState)
    builder.add_node("guardrail", guardrail_node)
    builder.add_node("retrieve_policy", retrieve_policy_node)
    builder.add_node("agent_reason", agent_reason_node)
    builder.add_node("hitl_approval", hitl_approval_node)

    builder.add_edge(START, "guardrail")
    builder.add_conditional_edges(
        "guardrail",
        route_after_guardrail,
        {"retrieve_policy": "retrieve_policy", END: END},
    )
    builder.add_edge("retrieve_policy", "agent_reason")
    builder.add_conditional_edges(
        "agent_reason",
        route_after_agent,
        {"hitl_approval": "hitl_approval", END: END},
    )
    builder.add_edge("hitl_approval", END)

    return builder.compile(checkpointer=checkpointer)
