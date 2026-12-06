# n8n Workflows (`n8n/workflows`)

Importable n8n workflow definitions for approved refund settlement, mock payment gateway payout, audit receipt generation, and manager alert routing.

## Workflows

- **`refund_settlement.json`** — Production webhook workflow (`POST /webhook/refund-settlement`):
  1. **Webhook — Refund Settlement**: Receives signed refund settlement payloads dispatched by `apps/mcp-server` (`trigger_n8n_refund_flow`).
  2. **Validate Secret & Payload**: Verifies `X-Webhook-Secret` against `N8N_WEBHOOK_SECRET` and validates required settlement fields (`refund_request_id`, `tenant_slug`, `order_number`, `amount_cents`, `idempotency_key`, `approved_by_email`).
  3. **Simulate Gateway Payout & Audit**: Generates a deterministic `payout_reference`, routes high-value (`>$500`) refunds to `finance_wire_ach_reversal` (5–7 business days) vs. `card_gateway_refund` (2 business days), and builds a manager/finance alert payload.
  4. **Respond 200 Settled / Respond 4xx Rejected**: Returns the settlement receipt (`execution_id`, `payout_reference`, `settled_at`) to the MCP server for Postgres persistence and idempotency storage.

## Importing Into Local n8n

1. Start n8n via Docker Compose:
   ```powershell
   docker compose up -d n8n
   ```
2. Open `http://localhost:5678`, click **Workflows → Import from File**, and select `n8n/workflows/refund_settlement.json` (also mounted read-only inside the container at `/workflows/refund_settlement.json`).
3. Toggle the workflow **Active** so the production webhook endpoint `POST http://localhost:5678/webhook/refund-settlement` (and `http://n8n:5678/webhook/refund-settlement` from Docker) accepts requests.
