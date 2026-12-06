# Evaluation Suite (`evals`)

Contains:
- **`golden_dataset.json`** — 56 curated evaluation cases covering Policy QA (14), RBAC leakage (10), cross-tenant isolation (8), prompt-injection attacks (10), PII redaction (6), and end-to-end MCP tool + HITL triage (8).
- **`run_evals.py`** — Dual-mode evaluation suite & CI regression gate:
  - `--mode ci`: Fast offline deterministic gate executed in GitHub Actions (`.github/workflows/ci.yml`).
  - `--mode live`: Live end-to-end benchmark against Docker `ops-api` (`http://localhost:8000`), `ops-postgres`, `ops-mcp-server`, and Gemini, writing reproducible metrics to `golden_eval_results.json`.
- **`retrieval_benchmark.py`** — Head-to-head Recall@1 / Recall@3 / Recall@5 / MRR@5 comparison across Vector-Only, BM25-Only, Hybrid (RRF), and Hybrid + Reranker, plus a 27-run RBAC & cross-tenant zero-leakage audit (`retrieval_benchmark_results.json`).

## Running Evaluations

```powershell
# Offline CI regression gate (zero network/DB needed)
.\apps\api\.venv\Scripts\python.exe evals\run_evals.py --mode ci

# Live 56-case end-to-end eval suite (requires running Docker stack + seeded DB)
.\apps\api\.venv\Scripts\python.exe evals\run_evals.py --mode live

# Live 25-query retrieval ablation benchmark
.\apps\api\.venv\Scripts\python.exe evals\retrieval_benchmark.py
```
