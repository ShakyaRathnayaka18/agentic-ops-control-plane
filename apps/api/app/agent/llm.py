"""Google Gemini tool-calling client wrapper for the LangGraph support agent."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Protocol

from google import genai
from google.genai import types

from app.config import Settings


@dataclass(frozen=True, slots=True)
class ToolCallRequest:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True, slots=True)
class LLMTurnResult:
    text: str
    function_calls: list[ToolCallRequest] = field(default_factory=list)
    raw_content: Any = None
    input_tokens: int = 0
    output_tokens: int = 0


class AgentLLMClient(Protocol):
    @property
    def model_name(self) -> str: ...

    async def generate_turn(
        self,
        *,
        system_instruction: str,
        messages: list[dict[str, Any]],
    ) -> LLMTurnResult: ...


def build_agent_tool_declarations() -> list[types.Tool]:
    """Declare the 4 agent tools exposed to Gemini during triage."""
    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="lookup_order",
                    description=(
                        "Look up an order and its customer details (status, amount_cents, tier, "
                        "lifetime_value_cents, refund_count_90d, line items, purchase date) "
                        "scoped to the caller's tenant."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "order_number": types.Schema(
                                type=types.Type.STRING,
                                description="Order identifier such as ORD-1042 or GLX-9001.",
                            )
                        },
                        required=["order_number"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="check_payment_status",
                    description=(
                        "Check payment intent status, 14-day refund eligibility window, active "
                        "bank chargeback dispute blocks, serial-refund flags, and existing refund "
                        "requests for an order."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "order_number": types.Schema(
                                type=types.Type.STRING,
                                description="Order identifier such as ORD-1042.",
                            )
                        },
                        required=["order_number"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="create_support_ticket",
                    description=(
                        "Open an idempotent support ticket linked to an order or customer. "
                        "Always use priority P2 with subject prefix 'CHARGEBACK-REVIEW' for "
                        "disputed orders (status='disputed')."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "order_number": types.Schema(
                                type=types.Type.STRING,
                                description="Related order number (e.g., ORD-1046).",
                            ),
                            "subject": types.Schema(
                                type=types.Type.STRING,
                                description="Concise ticket subject line.",
                            ),
                            "description": types.Schema(
                                type=types.Type.STRING,
                                description="Detailed triage summary and policy citations.",
                            ),
                            "priority": types.Schema(
                                type=types.Type.STRING,
                                enum=["P1", "P2", "P3", "P4"],
                                description="Ticket priority per OPS-TRIAGE-01.",
                            ),
                        },
                        required=["subject", "description", "priority"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="propose_refund_request",
                    description=(
                        "Create a pending_approval refund request and PAUSE execution for "
                        "mandatory Human-in-the-Loop (HITL) manager/finance approval. "
                        "NEVER call this for disputed orders (status='disputed') or ineligible "
                        "refunds; for disputed orders open a P2 CHARGEBACK-REVIEW ticket instead."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "order_number": types.Schema(
                                type=types.Type.STRING,
                                description="Order identifier eligible for refund.",
                            ),
                            "amount_cents": types.Schema(
                                type=types.Type.INTEGER,
                                description="Refund amount in cents (e.g., 14900 for $149.00).",
                            ),
                            "reason": types.Schema(
                                type=types.Type.STRING,
                                description="Short justification referencing verified order facts.",
                            ),
                            "policy_code": types.Schema(
                                type=types.Type.STRING,
                                description=(
                                    "Applicable policy code from retrieved context "
                                    "(e.g., POL-14D-STD, ERR-DUP-CHG, ENT-GOODWILL-500, ERR-OUTAGE-SLA)."
                                ),
                            ),
                        },
                        required=["order_number", "amount_cents", "reason", "policy_code"],
                    ),
                ),
            ]
        )
    ]


class GeminiAgentLLMClient:
    """Async wrapper around `google-genai` `generate_content` with native tool calling."""

    def __init__(self, settings: Settings) -> None:
        self._api_key = settings.gemini_api_key.strip()
        self._model = settings.gemini_chat_model
        self._client: genai.Client | None = None
        self._tools = build_agent_tool_declarations()

    @property
    def model_name(self) -> str:
        return self._model

    def _get_client(self) -> genai.Client:
        if not self._api_key or self._api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is not configured.")
        if self._client is None:
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def _convert_messages(self, messages: list[dict[str, Any]]) -> list[types.Content]:
        contents: list[types.Content] = []
        for msg in messages:
            kind = msg["kind"]
            if kind == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=msg["text"])])
                )
            elif kind == "model_raw":
                contents.append(msg["raw_content"])
            elif kind == "tool_results":
                parts = [
                    types.Part.from_function_response(
                        name=item["name"],
                        response={"result": item["result"], "is_error": item["is_error"]},
                    )
                    for item in msg["items"]
                ]
                contents.append(types.Content(role="user", parts=parts))
        return contents

    def _generate_sync(
        self,
        *,
        system_instruction: str,
        messages: list[dict[str, Any]],
    ) -> LLMTurnResult:
        client = self._get_client()
        contents = self._convert_messages(messages)
        response = client.models.generate_content(
            model=self._model,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=self._tools,
                temperature=0.0,
            ),
        )

        usage = getattr(response, "usage_metadata", None)
        in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
        out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)

        candidate = response.candidates[0] if response.candidates else None
        raw_content = candidate.content if candidate else None

        calls: list[ToolCallRequest] = []
        text_parts: list[str] = []
        if raw_content and raw_content.parts:
            for part in raw_content.parts:
                fc = getattr(part, "function_call", None)
                if fc is not None and getattr(fc, "name", None):
                    calls.append(
                        ToolCallRequest(
                            name=str(fc.name),
                            arguments=dict(fc.args or {}),
                        )
                    )
                txt = getattr(part, "text", None)
                if txt:
                    text_parts.append(txt)

        return LLMTurnResult(
            text="\n".join(text_parts).strip(),
            function_calls=calls,
            raw_content=raw_content,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )

    async def generate_turn(
        self,
        *,
        system_instruction: str,
        messages: list[dict[str, Any]],
    ) -> LLMTurnResult:
        return await asyncio.to_thread(
            self._generate_sync,
            system_instruction=system_instruction,
            messages=messages,
        )
