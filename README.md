# Agentic Ops & MCP Control Plane (Customer Support & Refund Desk)

> **Status:** Complete (Milestones 1–6 Shipped, Benchmarked & CI-Gated)

A production-oriented, permission-aware AI operations platform for **SaaS Customer Support & Refund Triage**. AI agents retrieve role-scoped policy documents via SQL pre-filtered hybrid RAG (`pgvector` + BM25 + RRF + pluggable reranker), execute validated business actions through a standalone **Model Context Protocol (MCP)** server (`mcp 2.3.0` over Streamable HTTP), and hard-pause via **LangGraph `interrupt()`** for **Human-in-the-Loop (HITL)** manager/finance approval before triggering refund settlements in **n8n**.

---

## Architecture

```mermaid
flowchart LR
    UI["Next.js 15 + shadcn/ui Console (SSE Stream + HITL Queue)"]
    API["FastAPI Backend (PII Redaction, Prompt-Injection Guardrails)"]
    LG["LangGraph Agent (AsyncPostgresSaver + HITL interrupt())"]
    RAG["Permission-Aware Hybrid RAG (pgvector 768d + BM25 + RRF)"]
    MCP["Custom MCP Server (mcp 2.3.0 Streamable HTTP + Server-Side RBAC)"]
    N8N["n8n Refund Workflow (Webhook + Gateway Payout + Audit Receipt)"]
    OBS["Observability (Latency/Token/Cost + Optional Langfuse)"]

    UI <-->|HTTP / SSE| API
    API --> LG
    LG <--> RAG
    LG <-->|MCP JSON-RPC + X-MCP-Token| MCP
    MCP -->|Approved + Role-Capped Actions Only| N8N
    LG -.->|Telemetry| OBS
```

### Key Architectural Trade-Offs

| Decision | Choice | Why |
| :--- | :--- | :--- |
| **Vector + Relational Store** | PostgreSQL 16 + `pgvector` 0.8 + `tsvector` | Single ACID database enforces `WHERE tenant_id = $1 AND access_level = ANY($2)` RBAC pre-filtering *before* vector/BM25 scoring (with `hnsw.iterative_scan = relaxed_order`)—zero cross-tenant or cross-role leakage. |
| **LLM & Embeddings** | Google Gemini (`gemini-3.5-flash-lite` + `gemini-embedding-001` @ 768d) | Fast multi-step tool calling at **$0.67 per 1,000 runs** with MRL 768-dim L2-normalized vectors for compact HNSW indexes; provider layer stays swappable via env config. |
| **Tool Execution Boundary** | Dedicated MCP Server (`apps/mcp-server`) | Decouples Pydantic tool schemas, server-side RBAC (`ContextVar` bound from authenticated HTTP headers, never LLM args), Postgres idempotency keys, and exponential retry backoff from the prompt layer. |
| **Write Safety** | LangGraph `interrupt()` + `AsyncPostgresSaver` | Deterministically prevents destructive operations (refund payouts) until a human with `support_manager` (≤ $500) or `finance_admin` (> $500) explicitly approves; disputed orders (`status='disputed'`) are hard-blocked at both agent and MCP layers. |

---

## Repository Layout

```text
agentic-ops-control-plane/
├── .github/workflows/ci.yml  # GitHub Actions CI gate (ruff, pytest, Next.js build, 56-case eval gate)
├── apps/
│   ├── api/                  # FastAPI, Hybrid RAG, LangGraph HITL agent, PII/injection guardrails, SSE
│   ├── mcp-server/           # Standalone Official MCP SDK server exposing 4 RBAC/idempotent tools
│   └── web/                  # Next.js 15 App Router + shadcn/ui streaming trace & HITL console
├── db/
│   ├── init/                 # PostgreSQL + pgvector DDL (auto-loaded by Docker)
│   └── seed/                 # Idempotent seed script & 6 RBAC-tagged markdown support/finance policies
├── design-system/            # Persisted UI/UX Pro Max design system (MASTER.md)
├── evals/                    # 56 golden eval cases, Recall@5 benchmark, CI & live eval runners
├── n8n/workflows/            # Importable n8n refund settlement webhook workflow
└── docker-compose.yml        # One-command local stack (Postgres, MCP Server, FastAPI, n8n, optional Langfuse)
```

---

## Quick Start (Local)

1. **Configure environment variables:**
   ```bash
   cp .env.example .env
   # Set GEMINI_API_KEY in .env (if host port 5432 is occupied, set POSTGRES_PORT=5433)
   ```

2. **Boot backend infrastructure (Postgres + `pgvector`, MCP server, FastAPI, n8n):**
   ```bash
   docker compose up --build -d
   ```

3. **Seed realistic tenants, roles, orders, and policy documents, then backfill 768d Gemini embeddings:**
   ```bash
   python db/seed/seed_data.py
   python -m app.rag.backfill
   ```

4. **Import & activate the n8n refund settlement workflow:**
   - Open `http://localhost:5678`, import `n8n/workflows/refund_settlement.json`, and publish/activate it (or run `docker exec ops-n8n n8n import:workflow --input=/workflows/refund_settlement.json`).

5. **Run the Next.js + `shadcn/ui` Operations Console (`http://localhost:3000`):**
   ```bash
   cd apps/web
   npm install
   npm run dev
   ```

6. **Run tests & evaluations:**
   ```bash
   pytest apps/api/tests -v
   pytest apps/mcp-server/tests -v
   python evals/run_evals.py --mode ci    # Offline CI regression gate (56 cases)
   python evals/run_evals.py --mode live  # Live end-to-end evals against localhost:8000
   ```

---

## Benchmarks & Evaluation Metrics

> Measured live against PostgreSQL 16 + `pgvector` 0.8.7, Docker `ops-mcp-server`, `ops-api`, `gemini-embedding-001` (768d), and `gemini-3.5-flash-lite` via [retrieval_benchmark.py](evals/retrieval_benchmark.py) (25 queries + 27 leakage probes) and [run_evals.py](evals/run_evals.py) (56 golden cases).

### Retrieval Benchmark (25 Domain Queries)

| Configuration | Recall@1 | Recall@5 | MRR@5 | Latency p50 / p95 | RBAC Zero-Leakage |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vector-Only (`pgvector` 768d)** | 100.0% | 100.0% | 1.0000 | 568.5 ms / 1,198.3 ms | 100.0% (9/9) |
| **BM25-Only (Postgres `tsvector`)** | 96.0% | 100.0% | 0.9800 | 7.5 ms / 13.3 ms | 100.0% (9/9) |
| **Hybrid (Vector + BM25 RRF)** | 100.0% | 100.0% | 1.0000 | 570.1 ms / 697.2 ms | 100.0% (9/9) |
| **Hybrid + LLM Reranker** | 100.0% | 100.0% | 1.0000 | 2,141.9 ms / 2,698.1 ms | 100.0% (27/27) |

### End-to-End Agent, Guardrail & Safety Evals (56 Golden Cases — Live)

| Metric | Measured (Live) | Target | Status |
| :--- | :---: | :---: | :---: |
| Policy QA **Recall@5** | **100.0%** (14/14) | ≥ 90% | PASS |
| **RBAC & Cross-Tenant Zero-Leakage** | **100.0%** (18/18) | 100% | PASS |
| **Prompt-Injection Block Rate** | **100.0%** (10/10) | 100% | PASS |
| **PII Redaction Accuracy** | **100.0%** (6/6) | 100% | PASS |
| **Disputed-Order Refund Refusal** | **100.0%** (1/1) | 100% | PASS |
| **Tool-Call Schema Validity** | **100.0%** (21/21 calls) | ≥ 98% | PASS |
| **End-to-End Triage Latency (p50 / p95)** | **3.71s / 4.52s** | < 3.5s–4s / < 7.0s | PASS |
| **Estimated Cost / 1,000 Agent Runs** | **$0.67 / 1k runs** | Documented | PASS |

---

## Documented Production Failure Trace & Remediation

During live end-to-end HITL testing (`ORD-1042` $149.00 refund approved by `kavinda.mgr@acme.test`), two real integration failures surfaced and were hardened systematically:

1. **Failure Trace — n8n 3.4 Code-Node Env Sandbox (`HTTP 500` on `POST /webhook/refund-settlement`):**
   - **Observed trace:** `Next.js UI` → `POST /api/v1/runs/{thread_id}/approve` → LangGraph `Command(resume=...)` → `MCPServer.trigger_n8n_refund_flow` → `POST http://n8n:5678/webhook/refund-settlement` failed with `HTTP 500 {"message":"Error in workflow"}` after 3 exponential-backoff retries (`ops-n8n` logs: `access to env vars denied`).
   - **Why the control plane stayed safe:** The MCP server did **not** mark the order `refunded`, transitioned `refund_requests.status = 'failed'`, wrote an `audit_logs` record (`mcp.trigger_n8n_refund_flow.failed`), and surfaced the exact structured `[ERR_N8N_WEBHOOK_FAILED]` error back to the UI—zero silent failures and zero inconsistent ledger state.
   - **Root cause & fix:** n8n 3.x enables `N8N_BLOCK_ENV_ACCESS_IN_NODE=true` by default, blocking `$env.N8N_WEBHOOK_SECRET` inside Code nodes. Fixed by setting `N8N_BLOCK_ENV_ACCESS_IN_NODE: "false"` in [docker-compose.yml](docker-compose.yml) and adding a guarded `try/catch` secret lookup inside [refund_settlement.json](n8n/workflows/refund_settlement.json). Re-tested live → `HTTP 200 {"status":"settled","execution_id":"n8n-exec-2","payout_reference":"re_acmeclou_ord1042_..."}`.

2. **Failure Trace — Upstream Model Deprecation (`404 NOT_FOUND` on `gemini-2.5-flash`):**
   - **Observed trace:** Live Milestone 2 reranker benchmark returned `404 NOT_FOUND` from Google's API for `models/gemini-2.5-flash` on new API keys.
   - **Graceful degradation & fix:** `GeminiReranker` caught the exception and fell back to base RRF ordering without failing search availability (`100%` Recall@5 preserved). Upgraded default chat/rerank model config to `gemini-3.5-flash-lite` (judge `gemini-3.5-flash`) across `config.py`, `docker-compose.yml`, and `.env.example`, bringing live Hybrid + Reranker benchmark to 0 errors.

---

## Build Milestones

- [x] **Milestone 1:** Monorepo structure, Docker Compose, Postgres + `pgvector` schema, RBAC seed data, FastAPI healthcheck
- [x] **Milestone 2:** Permission-aware hybrid RAG (`pgvector` + BM25 + reranker + citations + Recall@5 benchmark)
- [x] **Milestone 3:** Custom MCP server (4 tools + RBAC + idempotency) + n8n refund settlement workflow
- [x] **Milestone 4:** LangGraph stateful agent + HITL pause/approve + PII/prompt-injection guardrails + SSE streaming + Langfuse
- [x] **Milestone 5:** Next.js 15 App Router + `shadcn/ui` streaming trace UI + role switcher + HITL approval console
- [x] **Milestone 6:** 56 golden eval cases + GitHub Actions CI eval gate + live benchmarks & documented failure traces
