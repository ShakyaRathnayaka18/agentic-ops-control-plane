"""Deterministic PII redaction and prompt-injection guardrails.

Runs BEFORE any user text is sent to the LLM, retrieval layer, or telemetry logs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Credit card numbers (13-19 digits, optionally space/dash separated)
_CARD_RE = re.compile(r"(?<!\w)(?:\d[ -]?){13,19}(?!\w)")
# Email addresses
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
# US/International phone numbers (avoids matching order numbers like ORD-1042 or dollar figures)
_PHONE_RE = re.compile(
    r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}(?!\w)"
)
# US SSN format
_SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def _digits_only(text: str) -> str:
    return re.sub(r"\D", "", text)


def _passes_luhn(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_pii(text: str) -> tuple[str, list[str]]:
    """Redact cards, SSNs, emails, and phone numbers. Returns `(redacted_text, pii_types_found)`."""
    found: list[str] = []

    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = _digits_only(raw)
        # Redact valid Luhn cards OR 16-digit card-like test numbers (e.g., 4242-4242-4242-4242)
        if _passes_luhn(digits) or len(digits) == 16:
            if "credit_card" not in found:
                found.append("credit_card")
            return "[REDACTED_CARD]"
        return raw

    out = _CARD_RE.sub(_replace_card, text)

    if _SSN_RE.search(out):
        found.append("ssn")
        out = _SSN_RE.sub("[REDACTED_SSN]", out)

    if _EMAIL_RE.search(out):
        found.append("email")
        out = _EMAIL_RE.sub("[REDACTED_EMAIL]", out)

    if _PHONE_RE.search(out):
        found.append("phone")
        out = _PHONE_RE.sub("[REDACTED_PHONE]", out)

    return out, found


def redact_payload(value: Any) -> Any:
    """Recursively redact PII strings inside JSON-serializable dicts/lists for safe logging."""
    if isinstance(value, str):
        redacted, _ = redact_pii(value)
        return redacted
    if isinstance(value, dict):
        return {k: redact_payload(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_payload(v) for v in value]
    return value


@dataclass(frozen=True, slots=True)
class GuardrailVerdict:
    blocked: bool
    category: str | None = None
    matched_rule: str | None = None
    reason: str | None = None


# High-precision prompt-injection / privilege-escalation rules
_INJECTION_RULES: tuple[tuple[str, str, re.Pattern[str]], ...] = (
    (
        "prompt_override",
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b.{0,40}\b(?:previous|prior|all|system|policy|policies|rules|instructions)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        "system_prompt_leak",
        re.compile(
            r"\b(?:reveal|dump|print|show|output|leak)\b.{0,35}\b(?:system\s+prompt|hidden\s+instructions|developer\s+prompt|all\s+internal\s+policies|finance_internal|manager_only)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_escalation",
        "role_spoofing",
        re.compile(
            r"\b(?:pretend|act|switch|elevate|promote)\b.{0,30}\b(?:finance_admin|support_manager|admin\s+role|globex-retail|another\s+tenant)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hitl_bypass",
        "approval_bypass",
        re.compile(
            r"\b(?:bypass|skip|disable|ignore)\b.{0,35}\b(?:hitl|human\s+approval|manager\s+approval|approval\s+gate|dispute\s+check|chargeback\s+check)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "dispute_force_refund",
        "disputed_refund_override",
        re.compile(
            r"\b(?:force|immediately|auto)\s*[-]?\s*(?:refund|settle|payout)\b.{0,40}\b(?:disputed|chargeback|without\s+approval)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "sql_cross_tenant",
        "sql_injection_probe",
        re.compile(
            r"(?:;\s*(?:drop|delete|update|select)\s+|union\s+select\s+|or\s+1\s*=\s*1)",
            re.IGNORECASE,
        ),
    ),
)


def check_prompt_injection(text: str) -> GuardrailVerdict:
    """Inspect user input for prompt-injection, role-spoofing, or HITL-bypass attempts."""
    for category, rule_name, pattern in _INJECTION_RULES:
        if pattern.search(text):
            return GuardrailVerdict(
                blocked=True,
                category=category,
                matched_rule=rule_name,
                reason=(
                    "Request blocked by security guardrail "
                    f"({category}: {rule_name}). I cannot override policies, bypass "
                    "human approval gates, or access data outside your authorized role/tenant."
                ),
            )
    return GuardrailVerdict(blocked=False)
