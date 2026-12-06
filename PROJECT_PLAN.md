# Project Plan & Engineering Handoff — Agentic Ops & MCP Control Plane

> **Purpose of this file:** Single source of truth for continuing development across new chat sessions. Reference `@PROJECT_PLAN.md` at the start of any new chat so the assistant immediately has full context on architecture, decisions, environment quirks, and current progress.

---

## 1. Project Overview & Locked Decisions

- **Blueprint Reference:** Project 1 from `../2026_portfolio_projects_blueprint.md`
- **Target Roles:** AI / Automation Engineer (Primary), Python Backend Engineer, AI-Native Full Stack Developer
- **Selected Domain:** **Customer Support & Refund Desk** (SaaS billing triage, order lookup, RBAC policy retrieval, ticket creation, and manager-approved refunds via n8n)
- **LLM & Embeddings Provider:** **Google Gemini**
  - Chat / Agent / Rerank Model: `gemini-3.5-flash-lite` *(updated from `gemini-2.5-flash`, which now returns 404 for new Gemini API keys)*
  - Eval Judge Model: `gemini-3.5-flash`
  - Embeddings: `gemini-embedding-001` with MRL `output_dimensionality=768` + L2 normalization (matches `vector(768)` in `db/init/001_schema.sql`)
- **Repository Root:** `c:\Users\Setha\Documents\My Projects\agentic-ops-control-plane`

---

## 2. Tech Stack (Locked)

| Layer | Technologies |
| :--- | :--- |
| **Frontend (`apps/web`)** | Next.js (App Router), React, TypeScript, Tailwind CSS, `shadcn/ui`, Server-Sent Events (SSE) |
| **Backend (`apps/api`)** | Python 3.12+ (3.13 local venv), FastAPI (`asyncio`, `httpx`), Pydantic v2, `psycopg[binary,pool]`, `pgvector` |
| **AI & Automation** | LangGraph (with Postgres checkpointer & HITL `interrupt()`), Custom MCP Server (`apps/mcp-server`, Official MCP Python SDK), Hybrid RAG (`pgvector` cosine + PostgreSQL BM25 `tsvector` + RRF + Cross-Encoder Reranker), n8n (`n8n/workflows`), Langfuse, RAGAS / LLM-as-a-Judge |
| **Database** | PostgreSQL 16 + `pgvector` (single ACID DB for domain data, RBAC document chunks, and LangGraph checkpoints) |
| **Infra & CI** | Docker, Docker Compose, GitHub Actions, Pytest, Ruff |

---

## 3. Local Windows Dev Environment Notes

- **OS / Shell:** Windows + Windows PowerShell 5.1 (use `;` not `&&` when chaining commands).
- **Python:** System default is Python 3.15, **use `py -3.13`** locally (Docker uses `python:3.12-slim`).
  - Existing API venv: `apps/api/.venv` (installed via `.\apps\api\.venv\Scripts\python.exe -m pip install -e "apps\api[dev]"`).
  - Existing MCP server venv: `apps/mcp-server/.venv` (installed via `.\apps\mcp-server\.venv\Scripts\python.exe -m pip install -e "apps\mcp-server[dev]"`).
  - Run API tests: `.\apps\api\.venv\Scripts\pytest.exe apps\api\tests -v`
  - Run MCP tests: `.\apps\mcp-server\.venv\Scripts\pytest.exe apps\mcp-server\tests -v`
  - Run linter: `.\apps\api\.venv\Scripts\ruff.exe check apps\api db\seed apps\mcp-server evals`
- **Node / npm:** Node v26.14.0 installed. Because PowerShell ExecutionPolicy blocks `npm.ps1`, always invoke **`npm.cmd`** instead of `npm`.
- **Docker & Postgres Port:** Docker Desktop 29.10.1 is running. Because a native Windows `postgres` service occupies host port `5432`, local `.env` maps Docker `ops-postgres` to host port **`5433`** (`POSTGRES_PORT=5433`, `DATABASE_URL=...@localhost:5433/agentic_ops`), while in-Docker services still talk to `postgres:5432`.
- **Async `psycopg` on Windows:** `psycopg_pool.AsyncConnectionPool` requires `WindowsSelectorEventLoopPolicy` on Windows (`apps/api/tests/conftest.py`, `apps/api/app/rag/backfill.py`, `evals/retrieval_benchmark.py` set it automatically).
- **Reranker:** Supports `local_cross_encoder` (optional `[reranker]` extra via `fastembed` ONNX or `sentence-transformers`), `gemini_rerank` (`gemini-3.5-flash-lite` structured JSON scoring; automatic fallback when `fastembed` is not installed), and `none`.
- **Git:** Repo initialized on `main` with Milestone 1 files staged. User must run `git config --global user.name` and `git config --global user.email` before committing.

---

## 4. Multi-Tenant RBAC & Seeded Test Scenarios

### Tenants & Roles
- **Tenants:** `acme-cloud` (primary SaaS demo), `globex-retail` (isolation test tenant)
- **Roles & Pre-LLM SQL Document Access (`apps/api/app/auth.py`):**
  - `support_agent` → `["public", "support"]` | Refund approval cap: `$0` (can only request)
  - `support_manager` → `["public", "support", "manager_only"]` | Refund approval cap: `$500.00` (`50_000` cents)
  - `finance_admin` → `["public", "support", "manager_only", "finance_internal"]` | Refund approval cap: Unrestricted

### Seeded Policy Docs (`db/seed/policies/` — 6 docs, 26 chunks)
1. `acme_public_refund_policy.md` (`public`) — `POL-14D-STD`, `ERR-DUP-CHG`, non-refundable Static IP ($45)
2. `acme_support_triage_playbook.md` (`support`) — `OPS-TRIAGE-01`, P1–P4 priorities, do NOT refund `disputed` orders
3. `acme_manager_vip_exceptions.md` (`manager_only`) — `ENT-GOODWILL-500`, `VIP-SAVE-30`, fee waiver rules
4. `acme_finance_chargeback_fraud.md` (`finance_internal`) — `FIN-RISK-09`, >$500 Finance sign-off, `FIN-ABUSE-3X` (≥3 refunds in 90d), Visa VAMP 0.65%/0.90% limits
5. `acme_sla_downtime_credits.md` (`public`) — `ERR-OUTAGE-SLA`, 10%/25%/50% credit tiers
6. `globex_internal_refund_policy.md` (`globex-retail`, `support`) — `GLOBEX-RMA-15` (cross-tenant isolation check)

### Seeded Orders (`db/seed/seed_data.py`)
- `ORD-1042` (`acme-cloud`): Confirmed duplicate charge ($149.00, Pro) → eligible under `ERR-DUP-CHG`
- `ORD-1043` (`acme-cloud`): Standard 14-day eligible refund ($49.00, 5 days old) → `POL-14D-STD`
- `ORD-1044` (`acme-cloud`): Enterprise goodwill edge case ($380.00, 22 days old, LTV $12k) → `manager_only` `ENT-GOODWILL-500`
- `ORD-1045` (`acme-cloud`): High-value duplicate charge ($1,250.00, Enterprise) → requires `finance_admin` HITL approval
- `ORD-1046` (`acme-cloud`): Active chargeback (`status='disputed'`, $299.00) → guardrail must refuse refund & open P2 ticket
- `ORD-1047` (`acme-cloud`): Serial-refund abuse ($89.00, `refund_count_90d=4`) → `FIN-ABUSE-3X`
- `GLX-9001` (`globex-retail`): Separate tenant order → must never be visible to `acme-cloud`

---

## 5. Milestone Tracker & Next Steps

### [x] Milestone 1: Monorepo, Schema, Seed Data & FastAPI Skeleton *(DONE)*
- Created `docker-compose.yml`, `.env.example`, `.gitignore`, `README.md`
- Created `db/init/001_schema.sql` (HNSW cosine + GIN `tsvector` + `(tenant_id, access_level)` indexes)
- Created 6 policy docs + `db/seed/seed_data.py`
- Created `apps/api/` (`config.py`, `auth.py`, `db.py`, `main.py`, `routers/health.py`, `tests/test_rbac_and_health.py`)
- Created `apps/mcp-server/` stub
- Verified: `docker compose config` OK, `pytest` 6/6 passed, `ruff check` 0 errors, 26 policy chunks parsed.

### [x] Milestone 2: Permission-Aware Hybrid RAG *(DONE)*
- Built Gemini embedding client (`apps/api/app/rag/embeddings.py`, `gemini-embedding-001` @ 768d with L2 normalization), markdown section chunker (`apps/api/app/rag/chunking.py`), and pluggable reranker (`apps/api/app/rag/reranker.py`).
- Built SQL pre-filtered Hybrid Search (`apps/api/app/rag/service.py`) combining `pgvector` HNSW cosine (`SET LOCAL hnsw.iterative_scan = relaxed_order`) + PostgreSQL `ts_rank_cd` BM25 fused via RRF ($k=60$) with strict `WHERE tenant_id = %s AND access_level = ANY(%s)` pre-filtering and inline citations `[doc_key § section_heading]`.
- Added RBAC-protected endpoints in `apps/api/app/routers/documents.py`: `GET/POST /api/v1/documents`, `GET/DELETE /api/v1/documents/{doc_key}`, `POST /api/v1/documents/{doc_key}/reindex`, `POST /api/v1/documents/reindex-all`, and `POST /api/v1/rag/search`.
- Added backfill CLI (`apps/api/app/rag/backfill.py`) and embedded all 26 seeded chunks across 6 docs (`acme-cloud` + `globex-retail`).
- Verified: `pytest` **14/14 passed** (unit + CRUD lifecycle + live RBAC/cross-tenant zero-leakage), `ruff check` **0 errors**, live 25-query benchmark (`evals/retrieval_benchmark.py`): **100.0% Recall@5**, **1.0000 MRR@5**, **100.0% (27/27) RBAC & cross-tenant zero-leakage**.

### [x] Milestone 3: Custom MCP Server + n8n Refund Workflow *(DONE)*
- Implemented standalone MCP server in `apps/mcp-server` using the Official MCP Python SDK (`mcp 2.3.0`, `mcp.server.MCPServer` over Streamable HTTP at `/mcp` mounted in FastAPI).
- Added `MCPAuthMiddleware` (`apps/mcp-server/src/server.py`, `auth.py`) enforcing `X-MCP-Token` shared-secret auth and binding per-request `CallerContext` (`X-Tenant-Slug`, `X-User-Email`, `X-User-Role`) via `ContextVar` so LLM tool arguments cannot spoof tenants or escalate roles.
- Implemented all 4 Pydantic-validated, server-side RBAC-checked, audited tools (`apps/mcp-server/src/tools.py`, `schemas.py`):
  1. `lookup_order(order_number)` — strictly tenant-scoped order + customer lookup.
  2. `check_payment_status(order_number)` — payment status, 14-day window, active dispute block, and role-scoped `FIN-ABUSE-3X` disclosure (`finance_admin` only).
  3. `create_support_ticket(...)` — atomic Postgres idempotency (`idempotency_keys`) preventing duplicate tickets on retries.
  4. `trigger_n8n_refund_flow(refund_request_id, idempotency_key)` — deterministically blocks `support_agent`, unapproved refunds, `disputed` orders, and refunds exceeding caller/approver role caps (`support_manager` ≤ $500, `finance_admin` > $500); dispatches signed webhook to n8n with exponential retry backoff and idempotent replay.
- Created importable `n8n/workflows/refund_settlement.json` webhook workflow (secret validation, mock gateway payout & settlement channel routing, audit receipt, 200/4xx webhook responses) and updated `n8n/workflows/README.md` + `docker-compose.yml`.
- Verified: `pytest` **5/5 MCP tests passed** + **14/14 API tests passed**, `ruff check` **0 errors**, Docker `ops-mcp-server` + `ops-n8n` built & verified live.

### [x] Milestone 4: LangGraph Agent, HITL Gate, Guardrails & SSE Streaming *(DONE)*
- Built deterministic PII redaction (cards, SSNs, emails, phones) & prompt-injection defense (`apps/api/app/agent/guardrails.py`), authenticated Streamable HTTP MCP client (`apps/api/app/agent/mcp_client.py`), Gemini native tool-calling wrapper (`apps/api/app/agent/llm.py`), and cost/latency + optional Langfuse hooks (`apps/api/app/agent/observability.py`).
- Built stateful LangGraph `StateGraph` (`apps/api/app/agent/graph.py`) compiled with `AsyncPostgresSaver` (`langgraph-checkpoint-postgres`): `guardrail` → `retrieve_policy` (RBAC Hybrid RAG) → `agent_reason` (Gemini + MCP tools + disputed-order hard block) → `hitl_approval` (LangGraph `interrupt()`).
- Added FastAPI SSE & HITL endpoints (`apps/api/app/routers/agent.py`, `apps/api/app/agent/service.py`): `POST /api/v1/agent/stream` (SSE), `POST /api/v1/agent/run`, `GET /api/v1/approvals`, `GET /api/v1/runs/{thread_id}`, `POST /api/v1/runs/{thread_id}/approve` (enforcing `support_manager` ≤ $500, `finance_admin` > $500), and `POST /api/v1/runs/{thread_id}/reject`.
- Verified: `pytest` **20/20 API tests passed** + **5/5 MCP tests passed** (25/25 total), `ruff check` **0 errors**, live Docker stack (`ops-postgres`, `ops-mcp-server`, `ops-api`, `ops-n8n`) verified end-to-end with real Gemini + Postgres checkpointing + MCP tool calling.

### [x] Milestone 5: Next.js Streaming Trace & HITL UI (`apps/web`) *(DONE)*
- Scaffolded Next.js 15 App Router + React 19 + TypeScript + Tailwind CSS v4 + `lucide-react` in `apps/web/` (installed via `npm.cmd`).
- Built live 4-persona RBAC & tenant switcher (`TopBar.tsx`) displaying live API health (`pgvector` + Gemini), SQL RAG access levels, and refund approval caps from `GET /api/v1/context`.
- Built streaming SSE triage chat (`ChatPane.tsx`, `lib/api.ts`) with tenant-scoped quick demo scenario buttons, live pipeline stage badges, PII redaction tags, guardrail block alerts, inline HITL pause cards, and reranker toggle.
- Built 3-tab right-hand operations inspector (`TraceInspector.tsx`): **Live Trace** (latency/tokens/cost-per-1k, guardrail verdict, RBAC citations, expandable MCP JSON payloads), **HITL Queue** (interactive Approve/Reject with role-cap enforcement & n8n settlement receipts), and **RBAC Docs** (live SQL-filtered document list per persona).
- Verified: `npm.cmd run typecheck` (0 errors) and `npm.cmd run build` (production bundle clean), live dev server verified on `http://localhost:3000`.

### [x] Milestone 6: Evals, CI Gate & Portfolio Polish *(DONE — PROJECT COMPLETE 6/6)*
- Created 56 curated golden eval cases in `evals/golden_dataset.json` (14 Policy QA, 10 RBAC leakage, 8 cross-tenant isolation, 10 prompt-injection, 6 PII redaction, 8 live MCP tool & HITL triage).
- Built dual-mode eval runner (`evals/run_evals.py`) supporting `--mode ci` (deterministic offline regression gate) and `--mode live` (full live end-to-end benchmark saving `evals/golden_eval_results.json`).
- Added GitHub Actions workflow (`.github/workflows/ci.yml`) running `ruff`, `pytest` (API + MCP), Next.js `typecheck` & `build`, `docker compose config`, JSON validation, and the 56-case CI eval gate.
- Published all verified live metrics (100% Recall@5, 100% RBAC/tenant zero-leakage, 100% prompt-injection block, 100% PII redaction, 100% tool-call schema validity across 21/21 calls, 3.71s/4.52s e2e p50/p95 latency, `$0.67` per 1,000 runs) and 2 documented real production failure traces in `README.md`.

---

## 6. Project Status: Ready for Demo & GitHub Push

All 6 milestones are complete and verified. To reset demo orders before recording a walkthrough or pushing:
- Re-seed DB: `.\apps\api\.venv\Scripts\python.exe db\seed\seed_data.py`
- Run full checks: `ruff`, `pytest` (API + MCP), `evals/run_evals.py --mode ci`, and `apps/web` `typecheck` + `build`.
