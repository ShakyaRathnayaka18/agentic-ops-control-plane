# Acme Cloud — Support Triage & Ticket Playbook

**Policy ID:** `OPS-TRIAGE-01`  
**Audience:** Internal Support Agents, Managers & Finance  
**Last Updated:** February 15, 2026

## 1. Mandatory Verification Sequence
Before proposing any refund or billing adjustment, every support agent must:
1. Look up the order using `lookup_order` to confirm payment status, purchase timestamp, and line items.
2. Verify whether the order status is `duplicate_charge`, `paid`, or `disputed`.
3. Never promise an instant payout in chat—all cash refunds require Human-in-the-Loop (HITL) manager approval before settlement via n8n.

## 2. Ticket Priority Matrix
- **P1 (Critical — 1 hour SLA):** Production outage affecting Enterprise tier, active payment gateway loop, or duplicate charge > $500.
- **P2 (High — 4 hour SLA):** Confirmed duplicate charge (`ERR-DUP-CHG`) under $500, or billing lockouts preventing login.
- **P3 (Normal — 24 hour SLA):** Standard 14-day refund inquiries (`POL-14D-STD`), invoice PDF corrections, SLA credit requests (`ERR-OUTAGE-SLA`).
- **P4 (Low — 48 hour SLA):** General plan questions and feature requests.

## 3. Disputed Orders (`status = disputed`)
If an order already has status `disputed` (an open bank chargeback), agents **must NOT** submit a standard refund request, as doing so risks double-debiting Acme Cloud. Instead, open a **P2** support ticket tagged `CHARGEBACK-REVIEW` and escalate to Finance.

## 4. Standard Refund Policy Codes
Always attach the matching policy code when creating a refund request:
- `POL-14D-STD`: Eligible standard 14-day refund.
- `ERR-DUP-CHG`: Confirmed duplicate charge.
- `ERR-OUTAGE-SLA`: Verified SLA uptime credit or refund.
