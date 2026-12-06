# Web UI (`apps/web`)

Next.js (App Router) + React 19 + TypeScript + Tailwind CSS v4 streaming operations console for the **Agentic Ops & MCP Control Plane**.

## Features
- **Live Persona & Multi-Tenant RBAC Switcher:** Switch between `Maya Perera` (`acme-cloud` / `support_agent`), `Kavinda Silva` (`support_manager`, \$500 cap), `Nadia Fernando` (`finance_admin`, unrestricted), and `Alex Tan` (`globex-retail`, isolated tenant).
- **Real-Time SSE Triage Chat:** Consumes `POST /api/v1/agent/stream` incrementally with one-click demo scenarios (duplicate refund, high-value refund, active chargeback refusal, VIP RBAC check, prompt-injection defense, cross-tenant probe) and optional LLM reranker toggle.
- **Live Operations Trace Inspector:** Displays guardrail & PII redaction status, RBAC-scoped policy citations, expandable MCP tool-call JSON payloads, latency, tokens, and estimated cost per 1,000 runs.
- **Interactive HITL Approval Queue & Live RBAC Policy Viewer:** Approve or reject paused LangGraph refund checkpoints with visual role-cap enforcement (`POST /api/v1/runs/{thread_id}/approve` & `/reject`) and inspect live SQL-filtered documents per persona (`GET /api/v1/documents`).

## Local Development (Windows PowerShell)

```powershell
Set-Location apps\web
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:3000` (expects FastAPI backend at `NEXT_PUBLIC_API_URL=http://localhost:8000`).
