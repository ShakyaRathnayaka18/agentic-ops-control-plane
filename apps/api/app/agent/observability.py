"""Token cost estimation, run trace metrics, and optional Langfuse telemetry hooks."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from app.agent.guardrails import redact_payload
from app.config import Settings

logger = logging.getLogger(__name__)

# Conservative per-1M-token USD pricing estimates for Gemini Flash-Lite / Flash models
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-embedding-001": (0.01, 0.0),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, (0.15, 0.60))
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 6)


@dataclass
class RunTrace:
    """In-memory structured run trace emitted to SSE and optionally flushed to Langfuse."""

    thread_id: str
    tenant_slug: str
    role: str
    model: str
    started_at: float = field(default_factory=time.perf_counter)
    input_tokens: int = 0
    output_tokens: int = 0
    spans: list[dict[str, Any]] = field(default_factory=list)
    langfuse_trace_id: str | None = None

    def record_usage(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))

    def add_span(self, name: str, latency_ms: float, metadata: dict[str, Any] | None = None) -> None:
        self.spans.append(
            {
                "name": name,
                "latency_ms": round(latency_ms, 2),
                "metadata": redact_payload(metadata or {}),
            }
        )

    def summary(self) -> dict[str, Any]:
        total_ms = round((time.perf_counter() - self.started_at) * 1000.0, 2)
        est_cost = estimate_cost_usd(self.model, self.input_tokens, self.output_tokens)
        return {
            "thread_id": self.thread_id,
            "model": self.model,
            "total_latency_ms": total_ms,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "estimated_cost_usd": est_cost,
            "estimated_cost_per_1k_runs_usd": round(est_cost * 1000.0, 4),
            "langfuse_trace_id": self.langfuse_trace_id,
            "spans": self.spans,
        }


class LangfuseTracer:
    """Optional Langfuse v2/v3 wrapper; no-op unless `LANGFUSE_ENABLED=true`."""

    def __init__(self, settings: Settings) -> None:
        self._enabled = settings.langfuse_enabled
        self._client: Any = None
        if self._enabled:
            try:
                from langfuse import Langfuse  # type: ignore[import-not-found]

                self._client = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                logger.info("Langfuse tracing initialized (%s).", settings.langfuse_host)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Langfuse enabled but unavailable (%s); tracing locally only.", exc)
                self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled and self._client is not None

    def flush_run(
        self,
        trace: RunTrace,
        *,
        user_email: str,
        redacted_input: str,
        output_text: str,
        status: str,
    ) -> None:
        if not self.enabled:
            return
        try:
            lf_trace = self._client.trace(
                id=trace.thread_id,
                name="agentic_ops_support_run",
                user_id=redact_payload(user_email),
                metadata={
                    "tenant_slug": trace.tenant_slug,
                    "role": trace.role,
                    "status": status,
                    "spans": trace.spans,
                },
                input=redacted_input,
                output=output_text,
            )
            trace.langfuse_trace_id = getattr(lf_trace, "id", trace.thread_id)
            lf_trace.generation(
                name="gemini_agent_reasoning",
                model=trace.model,
                input=redacted_input,
                output=output_text,
                usage={
                    "input": trace.input_tokens,
                    "output": trace.output_tokens,
                    "total": trace.input_tokens + trace.output_tokens,
                },
            )
            self._client.flush()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Langfuse trace flush failed: %s", exc)
