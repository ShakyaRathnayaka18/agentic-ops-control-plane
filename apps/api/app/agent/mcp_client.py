"""Authenticated Streamable HTTP client for calling `apps/mcp-server` tools."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.auth import RequestContext
from app.config import Settings


@dataclass(frozen=True, slots=True)
class MCPCallResult:
    tool_name: str
    arguments: dict[str, Any]
    is_error: bool
    result: Any
    latency_ms: float


class MCPClientProtocol(Protocol):
    async def call_tool(
        self,
        ctx: RequestContext,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> MCPCallResult: ...


class MCPHttpClient:
    """JSON-RPC Streamable HTTP client targeting the standalone MCP server (`/mcp`)."""

    def __init__(
        self,
        settings: Settings,
        *,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = settings.mcp_server_url
        self._token = settings.mcp_internal_token
        self._timeout = timeout_seconds
        self._injected_client = http_client
        self._req_counter = 0

    def _build_headers(self, ctx: RequestContext) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "X-MCP-Token": self._token,
            "X-Tenant-Slug": ctx.tenant_slug,
            "X-User-Email": ctx.user_email,
            "X-User-Role": ctx.role.value,
        }

    async def call_tool(
        self,
        ctx: RequestContext,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> MCPCallResult:
        started = time.perf_counter()
        self._req_counter += 1
        rpc_payload = {
            "jsonrpc": "2.0",
            "id": self._req_counter,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        }

        owns_client = self._injected_client is None
        client = self._injected_client or httpx.AsyncClient(timeout=self._timeout)
        try:
            resp = await client.post(
                self._url,
                headers=self._build_headers(ctx),
                json=rpc_payload,
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

            if resp.status_code != 200:
                return MCPCallResult(
                    tool_name=tool_name,
                    arguments=arguments,
                    is_error=True,
                    result=f"MCP HTTP {resp.status_code}: {resp.text[:300]}",
                    latency_ms=latency_ms,
                )

            body = resp.json()
            if "error" in body:
                return MCPCallResult(
                    tool_name=tool_name,
                    arguments=arguments,
                    is_error=True,
                    result=body["error"],
                    latency_ms=latency_ms,
                )

            res = body.get("result", {})
            is_error = bool(res.get("isError", False))
            if not is_error and res.get("structuredContent") is not None:
                parsed: Any = res["structuredContent"]
            else:
                text = "".join(
                    block.get("text", "")
                    for block in res.get("content", [])
                    if isinstance(block, dict) and block.get("type") == "text"
                )
                if is_error:
                    parsed = text or "MCP tool returned an error."
                else:
                    try:
                        parsed = json.loads(text)
                    except ValueError:
                        parsed = text

            return MCPCallResult(
                tool_name=tool_name,
                arguments=arguments,
                is_error=is_error,
                result=parsed,
                latency_ms=latency_ms,
            )
        except Exception as exc:  # noqa: BLE001
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return MCPCallResult(
                tool_name=tool_name,
                arguments=arguments,
                is_error=True,
                result=f"MCP transport error: {exc}",
                latency_ms=latency_ms,
            )
        finally:
            if owns_client:
                await client.aclose()
