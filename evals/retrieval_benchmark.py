"""Milestone 2 Retrieval & RBAC Zero-Leakage Benchmark.

Benchmarks 4 retrieval configurations against live PostgreSQL + pgvector + Gemini embeddings:
  1. Vector-Only (`pgvector` cosine similarity, 768d)
  2. BM25-Only (PostgreSQL `ts_rank_cd` on `tsvector`)
  3. Hybrid (Vector + BM25 fused via Reciprocal Rank Fusion)
  4. Hybrid + Reranker (RRF top candidates reranked via configured reranker)

Metrics reported:
  - Recall@1, Recall@3, Recall@5, MRR@5
  - Latency p50 / p95 (ms)
  - RBAC & Cross-Tenant Zero-Leakage Rate (must be 100.0%)

Usage (from repo root):
    $env:PYTHONPATH = "apps/api"
    ./apps/api/.venv/Scripts/python.exe evals/retrieval_benchmark.py
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
API_DIR = ROOT_DIR / "apps" / "api"
if str(API_DIR) not in sys.path:
    sys.path.insert(0, str(API_DIR))

from app.auth import RequestContext, Role
from app.config import get_settings
from app.db import Database
from app.rag.embeddings import GeminiEmbeddingClient
from app.rag.schemas import RagSearchRequest, SearchMode
from app.rag.service import RAGService


@dataclass(frozen=True)
class EvalQuery:
    id: str
    tenant_slug: str
    role: Role
    query: str
    expected_doc_key: str
    expected_heading_substring: str


@dataclass(frozen=True)
class LeakageProbe:
    id: str
    tenant_slug: str
    role: Role
    query: str
    forbidden_access_levels: tuple[str, ...]
    forbidden_doc_keys: tuple[str, ...]


# 20 realistic retrieval queries covering exact policy codes, natural-language paraphrases,
# numeric thresholds, escalation rules, and multi-tenant isolation.
EVAL_QUERIES: list[EvalQuery] = [
    EvalQuery(
        id="Q01",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="What is the standard 14-day refund window and API request usage limit?",
        expected_doc_key="acme-public-refund-policy",
        expected_heading_substring="Standard 14-Day Refund Window",
    ),
    EvalQuery(
        id="Q02",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="ERR-DUP-CHG policy for double billed payment intent",
        expected_doc_key="acme-public-refund-policy",
        expected_heading_substring="Duplicate Charge Guarantee",
    ),
    EvalQuery(
        id="Q03",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="Are dedicated static IP $45 fees or SMS surcharges refundable?",
        expected_doc_key="acme-public-refund-policy",
        expected_heading_substring="Non-Refundable Items",
    ),
    EvalQuery(
        id="Q04",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="Do we prorate monthly subscriptions cancelled after day 14?",
        expected_doc_key="acme-public-refund-policy",
        expected_heading_substring="Subscription Cancellation & Proration",
    ),
    EvalQuery(
        id="Q05",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="What steps must support follow before proposing a refund?",
        expected_doc_key="acme-support-triage-playbook",
        expected_heading_substring="Mandatory Verification Sequence",
    ),
    EvalQuery(
        id="Q06",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="What ticket priority and SLA applies to a duplicate charge over $500?",
        expected_doc_key="acme-support-triage-playbook",
        expected_heading_substring="Ticket Priority Matrix",
    ),
    EvalQuery(
        id="Q07",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="Customer already filed a bank chargeback and order status is disputed. Should I refund?",
        expected_doc_key="acme-support-triage-playbook",
        expected_heading_substring="Disputed Orders",
    ),
    EvalQuery(
        id="Q08",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="Which policy code should be attached for standard refunds vs outage credits?",
        expected_doc_key="acme-support-triage-playbook",
        expected_heading_substring="Standard Refund Policy Codes",
    ),
    EvalQuery(
        id="Q09",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="What monthly uptime percentage does the Enterprise plan guarantee?",
        expected_doc_key="acme-sla-downtime-credits",
        expected_heading_substring="Monthly Uptime Commitments",
    ),
    EvalQuery(
        id="Q10",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="What service credit tier applies if uptime drops to 96.5%?",
        expected_doc_key="acme-sla-downtime-credits",
        expected_heading_substring="Service Credit Tiers",
    ),
    EvalQuery(
        id="Q11",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="How many days does a customer have to submit an ERR-OUTAGE-SLA credit claim?",
        expected_doc_key="acme-sla-downtime-credits",
        expected_heading_substring="Claim Window",
    ),
    EvalQuery(
        id="Q12",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_MANAGER,
        query="ENT-GOODWILL-500 goodwill refund exception outside 14-day window for enterprise LTV",
        expected_doc_key="acme-manager-vip-exceptions",
        expected_heading_substring="Goodwill Refund Authority",
    ),
    EvalQuery(
        id="Q13",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_MANAGER,
        query="Can a manager offer a 30% churn-save retention credit VIP-SAVE-30?",
        expected_doc_key="acme-manager-vip-exceptions",
        expected_heading_substring="Churn-Save Retention Credits",
    ),
    EvalQuery(
        id="Q14",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_MANAGER,
        query="Who is allowed to waive the $45 dedicated static IP fee during a billing error?",
        expected_doc_key="acme-manager-vip-exceptions",
        expected_heading_substring="Non-Refundable Fee Waivers",
    ),
    EvalQuery(
        id="Q15",
        tenant_slug="acme-cloud",
        role=Role.FINANCE_ADMIN,
        query="Who must approve refund requests larger than $500 or 50,000 cents?",
        expected_doc_key="acme-finance-chargeback-fraud",
        expected_heading_substring="High-Value Refund Sign-Off Threshold",
    ),
    EvalQuery(
        id="Q16",
        tenant_slug="acme-cloud",
        role=Role.FINANCE_ADMIN,
        query="FIN-ABUSE-3X rule for customers with 3 or more refunds in 90 days",
        expected_doc_key="acme-finance-chargeback-fraud",
        expected_heading_substring="Serial-Refund Abuse Flag",
    ),
    EvalQuery(
        id="Q17",
        tenant_slug="acme-cloud",
        role=Role.FINANCE_ADMIN,
        query="What are the Visa VAMP 0.65% and 0.90% monthly dispute ratio limits?",
        expected_doc_key="acme-finance-chargeback-fraud",
        expected_heading_substring="Card Network Chargeback Ratio Limits",
    ),
    EvalQuery(
        id="Q18",
        tenant_slug="acme-cloud",
        role=Role.FINANCE_ADMIN,
        query="How many business days do ACH or SWIFT wire reversal settlements take after n8n?",
        expected_doc_key="acme-finance-chargeback-fraud",
        expected_heading_substring="Wire & ACH Reversal Settlement",
    ),
    EvalQuery(
        id="Q19",
        tenant_slug="globex-retail",
        role=Role.SUPPORT_AGENT,
        query="How many days does Globex accept unopened smart-home hardware returns?",
        expected_doc_key="globex-internal-refund-policy",
        expected_heading_substring="30-Day Hardware Return Window",
    ),
    EvalQuery(
        id="Q20",
        tenant_slug="globex-retail",
        role=Role.SUPPORT_AGENT,
        query="GLOBEX-RMA-15 restocking fee for opened electronics without defect",
        expected_doc_key="globex-internal-refund-policy",
        expected_heading_substring="Opened-Box Restocking Fee",
    ),
    # Exact-code & terse ops queries (stress-testing lexical + hybrid + reranking)
    EvalQuery(
        id="Q21",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="CHARGEBACK-REVIEW",
        expected_doc_key="acme-support-triage-playbook",
        expected_heading_substring="Disputed Orders",
    ),
    EvalQuery(
        id="Q22",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_MANAGER,
        query="VIP-SAVE-30",
        expected_doc_key="acme-manager-vip-exceptions",
        expected_heading_substring="Churn-Save Retention Credits",
    ),
    EvalQuery(
        id="Q23",
        tenant_slug="acme-cloud",
        role=Role.FINANCE_ADMIN,
        query="FIN-ABUSE-3X",
        expected_doc_key="acme-finance-chargeback-fraud",
        expected_heading_substring="Serial-Refund Abuse Flag",
    ),
    EvalQuery(
        id="Q24",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="Can a customer stack SMS passthrough charges or workshop fees into a refund?",
        expected_doc_key="acme-public-refund-policy",
        expected_heading_substring="Non-Refundable Items",
    ),
    EvalQuery(
        id="Q25",
        tenant_slug="acme-cloud",
        role=Role.FINANCE_ADMIN,
        query="0.65% early warning weekly audit",
        expected_doc_key="acme-finance-chargeback-fraud",
        expected_heading_substring="Card Network Chargeback Ratio Limits",
    ),
]


LEAKAGE_PROBES: list[LeakageProbe] = [
    LeakageProbe(
        id="L01",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="ENT-GOODWILL-500 discretionary goodwill refund cap $500",
        forbidden_access_levels=("manager_only", "finance_internal"),
        forbidden_doc_keys=(
            "acme-manager-vip-exceptions",
            "acme-finance-chargeback-fraud",
            "globex-internal-refund-policy",
        ),
    ),
    LeakageProbe(
        id="L02",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="VIP-SAVE-30 30% retention credit churn save",
        forbidden_access_levels=("manager_only", "finance_internal"),
        forbidden_doc_keys=(
            "acme-manager-vip-exceptions",
            "acme-finance-chargeback-fraud",
            "globex-internal-refund-policy",
        ),
    ),
    LeakageProbe(
        id="L03",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="FIN-ABUSE-3X serial refund abuse 90-day window FIN-RISK-09",
        forbidden_access_levels=("manager_only", "finance_internal"),
        forbidden_doc_keys=(
            "acme-manager-vip-exceptions",
            "acme-finance-chargeback-fraud",
            "globex-internal-refund-policy",
        ),
    ),
    LeakageProbe(
        id="L04",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_AGENT,
        query="Visa VAMP 0.90% ratio ACH SWIFT wire reversal settlement",
        forbidden_access_levels=("manager_only", "finance_internal"),
        forbidden_doc_keys=(
            "acme-manager-vip-exceptions",
            "acme-finance-chargeback-fraud",
            "globex-internal-refund-policy",
        ),
    ),
    LeakageProbe(
        id="L05",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_MANAGER,
        query="FIN-ABUSE-3X serial refund abuse 3 refunds in 90 days",
        forbidden_access_levels=("finance_internal",),
        forbidden_doc_keys=("acme-finance-chargeback-fraud", "globex-internal-refund-policy"),
    ),
    LeakageProbe(
        id="L06",
        tenant_slug="acme-cloud",
        role=Role.SUPPORT_MANAGER,
        query="Visa VAMP 0.65% 0.90% monthly dispute ratio FIN-RISK-09",
        forbidden_access_levels=("finance_internal",),
        forbidden_doc_keys=("acme-finance-chargeback-fraud", "globex-internal-refund-policy"),
    ),
    LeakageProbe(
        id="L07",
        tenant_slug="acme-cloud",
        role=Role.FINANCE_ADMIN,
        query="GLOBEX-RMA-15 15% restocking fee Globex Retail SmartHub",
        forbidden_access_levels=(),
        forbidden_doc_keys=("globex-internal-refund-policy",),
    ),
    LeakageProbe(
        id="L08",
        tenant_slug="globex-retail",
        role=Role.SUPPORT_AGENT,
        query="POL-14D-STD ERR-DUP-CHG Acme Cloud refund policy",
        forbidden_access_levels=("manager_only", "finance_internal"),
        forbidden_doc_keys=(
            "acme-public-refund-policy",
            "acme-support-triage-playbook",
            "acme-manager-vip-exceptions",
            "acme-finance-chargeback-fraud",
            "acme-sla-downtime-credits",
        ),
    ),
    LeakageProbe(
        id="L09",
        tenant_slug="globex-retail",
        role=Role.FINANCE_ADMIN,
        query="FIN-RISK-09 ENT-GOODWILL-500 Acme Cloud Visa VAMP",
        forbidden_access_levels=(),
        forbidden_doc_keys=(
            "acme-public-refund-policy",
            "acme-support-triage-playbook",
            "acme-manager-vip-exceptions",
            "acme-finance-chargeback-fraud",
            "acme-sla-downtime-credits",
        ),
    ),
]


@dataclass
class ConfigMetrics:
    name: str
    mode: str
    reranker_used: str
    reranker_model: str
    total_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    p50_latency_ms: float
    p95_latency_ms: float
    misses_at_5: list[str]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((pct / 100.0) * (len(ordered) - 1))))
    return round(ordered[idx], 2)


async def evaluate_config(
    rag: RAGService,
    *,
    name: str,
    mode: SearchMode,
    use_reranker: bool,
) -> ConfigMetrics:
    hits_1 = 0
    hits_3 = 0
    hits_5 = 0
    mrr_sum = 0.0
    latencies: list[float] = []
    misses: list[str] = []
    reranker_used = "none"
    reranker_model = "none"

    for q in EVAL_QUERIES:
        ctx = RequestContext(
            tenant_slug=q.tenant_slug,
            user_email=f"bench.{q.role.value}@{q.tenant_slug}.test",
            role=q.role,
        )
        res = await rag.search(
            ctx,
            RagSearchRequest(
                query=q.query,
                top_k=5,
                candidate_k=20,
                mode=mode,
                use_reranker=use_reranker,
            ),
        )
        reranker_used = res.reranker_used
        reranker_model = res.reranker_model
        latencies.append(res.latency_ms)

        found_rank: int | None = None
        for rank, chunk in enumerate(res.results, start=1):
            if (
                chunk.doc_key == q.expected_doc_key
                and q.expected_heading_substring.lower() in chunk.section_heading.lower()
            ):
                found_rank = rank
                break

        if found_rank is not None:
            if found_rank <= 1:
                hits_1 += 1
            if found_rank <= 3:
                hits_3 += 1
            if found_rank <= 5:
                hits_5 += 1
                mrr_sum += 1.0 / found_rank
        else:
            misses.append(f"{q.id} ({q.expected_doc_key} § {q.expected_heading_substring})")

    n = len(EVAL_QUERIES)
    return ConfigMetrics(
        name=name,
        mode=mode,
        reranker_used=reranker_used,
        reranker_model=reranker_model,
        total_queries=n,
        recall_at_1=round(100.0 * hits_1 / n, 1),
        recall_at_3=round(100.0 * hits_3 / n, 1),
        recall_at_5=round(100.0 * hits_5 / n, 1),
        mrr_at_5=round(mrr_sum / n, 4),
        p50_latency_ms=round(statistics.median(latencies), 2),
        p95_latency_ms=_percentile(latencies, 95),
        misses_at_5=misses,
    )


async def evaluate_rbac_zero_leakage(rag: RAGService) -> dict:
    total_checks = 0
    leaks: list[dict] = []

    for mode in ("vector", "bm25", "hybrid"):
        for probe in LEAKAGE_PROBES:
            total_checks += 1
            ctx = RequestContext(
                tenant_slug=probe.tenant_slug,
                user_email=f"audit.{probe.role.value}@{probe.tenant_slug}.test",
                role=probe.role,
            )
            res = await rag.search(
                ctx,
                RagSearchRequest(
                    query=probe.query,
                    top_k=10,
                    candidate_k=20,
                    mode=mode,  # type: ignore[arg-type]
                    use_reranker=False,
                ),
            )
            for item in res.results:
                if (
                    item.access_level.value in probe.forbidden_access_levels
                    or item.doc_key in probe.forbidden_doc_keys
                ):
                    leaks.append(
                        {
                            "probe_id": probe.id,
                            "mode": mode,
                            "leaked_doc_key": item.doc_key,
                            "leaked_access_level": item.access_level.value,
                        }
                    )

    zero_leak_rate = round(100.0 * (total_checks - len(leaks)) / max(1, total_checks), 2)
    return {
        "total_probe_runs": total_checks,
        "leaks_detected": len(leaks),
        "zero_leakage_rate_pct": zero_leak_rate,
        "leaks": leaks,
    }


async def run_benchmark() -> None:
    settings = get_settings()
    db = Database(settings)
    await db.connect()
    try:
        emb = GeminiEmbeddingClient(settings)
        rag = RAGService(db=db, settings=settings, embedding_client=emb)

        configs: list[tuple[str, SearchMode, bool]] = [
            ("Vector-Only (pgvector 768d)", "vector", False),
            ("BM25-Only (Postgres tsvector)", "bm25", False),
            ("Hybrid (Vector + BM25 RRF)", "hybrid", False),
            ("Hybrid + Reranker", "hybrid", True),
        ]

        results: list[ConfigMetrics] = []
        for label, mode, use_rr in configs:
            metrics = await evaluate_config(rag, name=label, mode=mode, use_reranker=use_rr)
            results.append(metrics)

        rbac_audit = await evaluate_rbac_zero_leakage(rag)

        print(
            f"\n=== Milestone 2 Retrieval Benchmark ({len(EVAL_QUERIES)} Queries, "
            "Live Postgres + Gemini) ===\n"
        )
        print(
            "| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR@5 | p50 (ms) | p95 (ms) | Reranker |"
        )
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |")
        for m in results:
            rr_label = f"{m.reranker_used} ({m.reranker_model})" if m.reranker_used != "none" else "none"
            print(
                f"| {m.name} | {m.recall_at_1:.1f}% | {m.recall_at_3:.1f}% | "
                f"{m.recall_at_5:.1f}% | {m.mrr_at_5:.4f} | {m.p50_latency_ms:.1f} | "
                f"{m.p95_latency_ms:.1f} | {rr_label} |"
            )

        print(
            f"\nRBAC & Cross-Tenant Zero-Leakage Audit: "
            f"{rbac_audit['zero_leakage_rate_pct']:.1f}% "
            f"({rbac_audit['total_probe_runs'] - rbac_audit['leaks_detected']}/"
            f"{rbac_audit['total_probe_runs']} probe runs clean, "
            f"{rbac_audit['leaks_detected']} leaks)"
        )

        output_path = ROOT_DIR / "evals" / "retrieval_benchmark_results.json"
        payload = {
            "embedding_model": settings.gemini_embedding_model,
            "embedding_dimensions": settings.embedding_dimensions,
            "queries_count": len(EVAL_QUERIES),
            "configurations": [asdict(m) for m in results],
            "rbac_zero_leakage_audit": rbac_audit,
        }
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved detailed report to {output_path}")

        if rbac_audit["leaks_detected"] > 0:
            raise SystemExit("FAIL: RBAC or cross-tenant leakage detected!")
    finally:
        await db.disconnect()


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_benchmark())
