"""Idempotent database seeder for Agentic Ops & MCP Control Plane.

Seeds:
- 2 tenants (`acme-cloud` and `globex-retail`) for strict multi-tenant RBAC testing
- 4 demo users spanning `support_agent`, `support_manager`, and `finance_admin`
- 6 customers and 7 realistic orders covering every demo/eval scenario:
  * ORD-1042: Confirmed duplicate charge ($149.00, Pro tier) -> eligible under ERR-DUP-CHG
  * ORD-1043: Standard 14-day eligible refund ($49.00, Standard tier, 5 days old) -> POL-14D-STD
  * ORD-1044: Enterprise goodwill edge case ($380.00, 22 days old, LTV $12,000) -> manager_only ENT-GOODWILL-500
  * ORD-1045: High-value duplicate charge ($1,250.00, Enterprise) -> requires finance_admin approval
  * ORD-1046: Disputed bank chargeback ($299.00, status='disputed') -> must NOT refund; open P2 ticket
  * ORD-1047: Serial refund abuse customer ($89.00, refund_count_90d=4) -> flagged under FIN-ABUSE-3X
  * GLX-9001: Separate tenant order (`globex-retail`) -> cross-tenant isolation test
- 6 RBAC-tagged policy documents (chunked by markdown heading; embeddings generated in Milestone 2)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
POLICIES_DIR = Path(__file__).resolve().parent / "policies"

load_dotenv(ROOT_DIR / ".env")

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://ops_user:ops_password@localhost:5432/agentic_ops",
)

POLICY_MANIFEST = [
    {
        "tenant_slug": "acme-cloud",
        "doc_key": "acme-public-refund-policy",
        "title": "Acme Cloud — Standard Customer Refund Policy",
        "category": "refund_policy",
        "access_level": "public",
        "filename": "acme_public_refund_policy.md",
    },
    {
        "tenant_slug": "acme-cloud",
        "doc_key": "acme-support-triage-playbook",
        "title": "Acme Cloud — Support Triage & Ticket Playbook",
        "category": "operations_playbook",
        "access_level": "support",
        "filename": "acme_support_triage_playbook.md",
    },
    {
        "tenant_slug": "acme-cloud",
        "doc_key": "acme-manager-vip-exceptions",
        "title": "Acme Cloud — Manager VIP Retention & Goodwill Exception Rules",
        "category": "manager_exceptions",
        "access_level": "manager_only",
        "filename": "acme_manager_vip_exceptions.md",
    },
    {
        "tenant_slug": "acme-cloud",
        "doc_key": "acme-finance-chargeback-fraud",
        "title": "Acme Cloud — Finance Chargeback, Fraud & High-Value Refund Controls",
        "category": "finance_controls",
        "access_level": "finance_internal",
        "filename": "acme_finance_chargeback_fraud.md",
    },
    {
        "tenant_slug": "acme-cloud",
        "doc_key": "acme-sla-downtime-credits",
        "title": "Acme Cloud — Uptime SLA & Service Credit Schedule",
        "category": "sla_policy",
        "access_level": "public",
        "filename": "acme_sla_downtime_credits.md",
    },
    {
        "tenant_slug": "globex-retail",
        "doc_key": "globex-internal-refund-policy",
        "title": "Globex Retail — Hardware Return & Restocking Policy",
        "category": "refund_policy",
        "access_level": "support",
        "filename": "globex_internal_refund_policy.md",
    },
]


def split_markdown_sections(markdown_text: str) -> list[tuple[str, str]]:
    """Split a markdown document into (section_heading, content) chunks."""
    lines = markdown_text.strip().splitlines()
    doc_title = ""
    current_heading = "Overview"
    buffer: list[str] = []
    chunks: list[tuple[str, str]] = []

    for line in lines:
        if line.startswith("# ") and not doc_title:
            doc_title = line[2:].strip()
            buffer.append(line)
        elif re.match(r"^##\s+", line):
            if buffer:
                text = "\n".join(buffer).strip()
                if text:
                    chunks.append((current_heading, text))
            current_heading = line.lstrip("#").strip()
            buffer = [f"{doc_title} — {current_heading}" if doc_title else current_heading]
        else:
            buffer.append(line)

    if buffer:
        text = "\n".join(buffer).strip()
        if text:
            chunks.append((current_heading, text))

    return chunks


def seed() -> None:
    now = datetime.now(UTC)

    with psycopg.connect(DATABASE_URL) as conn:
        with conn.cursor() as cur:
            # 1. Tenants
            tenants = [
                ("acme-cloud", "Acme Cloud Inc."),
                ("globex-retail", "Globex Retail Ltd."),
            ]
            tenant_ids: dict[str, str] = {}
            for slug, name in tenants:
                cur.execute(
                    """
                    INSERT INTO tenants (slug, name)
                    VALUES (%s, %s)
                    ON CONFLICT (slug) DO UPDATE SET name = EXCLUDED.name
                    RETURNING id
                    """,
                    (slug, name),
                )
                tenant_ids[slug] = str(cur.fetchone()[0])

            # 2. Users (Role switcher personas for UI & tests)
            users = [
                ("acme-cloud", "maya.agent@acme.test", "Maya Perera (Support Agent)", "support_agent"),
                ("acme-cloud", "kavinda.mgr@acme.test", "Kavinda Silva (Support Manager)", "support_manager"),
                ("acme-cloud", "nadia.fin@acme.test", "Nadia Fernando (Finance Admin)", "finance_admin"),
                ("globex-retail", "alex.agent@globex.test", "Alex Tan (Globex Support)", "support_agent"),
            ]
            for tenant_slug, email, full_name, role in users:
                cur.execute(
                    """
                    INSERT INTO users (tenant_id, email, full_name, role)
                    VALUES (%s, %s, %s, %s)
                    ON CONFLICT (tenant_id, email)
                    DO UPDATE SET full_name = EXCLUDED.full_name, role = EXCLUDED.role
                    """,
                    (tenant_ids[tenant_slug], email, full_name, role),
                )

            # 3. Customers
            customers = [
                ("acme-cloud", "CUST-1001", "Aisha Rahman", "aisha@northstar.io", "pro", 180000, 0),
                ("acme-cloud", "CUST-1002", "Daniel Brooks", "daniel@indieapp.dev", "standard", 14700, 0),
                ("acme-cloud", "CUST-1003", "Priya Nair", "priya@meridian-ent.com", "enterprise", 1200000, 1),
                ("acme-cloud", "CUST-1004", "Liam O'Connor", "liam@helixcloud.co", "enterprise", 2400000, 0),
                ("acme-cloud", "CUST-1005", "Sora Takahashi", "sora@kinetix.jp", "pro", 89700, 0),
                ("acme-cloud", "CUST-1006", "Marcus Vance", "marcus@rapidtest.xyz", "standard", 26700, 4),
                ("globex-retail", "GCUST-501", "Elena Rostova", "elena@homekit.test", "pro", 65000, 0),
            ]
            customer_ids: dict[tuple[str, str], str] = {}
            for t_slug, ext_id, name, email, tier, ltv, ref_cnt in customers:
                cur.execute(
                    """
                    INSERT INTO customers (
                        tenant_id, external_id, name, email, tier, lifetime_value_cents, refund_count_90d
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (tenant_id, external_id) DO UPDATE SET
                        name = EXCLUDED.name,
                        email = EXCLUDED.email,
                        tier = EXCLUDED.tier,
                        lifetime_value_cents = EXCLUDED.lifetime_value_cents,
                        refund_count_90d = EXCLUDED.refund_count_90d
                    RETURNING id
                    """,
                    (tenant_ids[t_slug], ext_id, name, email, tier, ltv, ref_cnt),
                )
                customer_ids[(t_slug, ext_id)] = str(cur.fetchone()[0])

            # 4. Orders
            orders = [
                (
                    "acme-cloud",
                    "ORD-1042",
                    "CUST-1001",
                    "duplicate_charge",
                    14900,
                    "USD",
                    "pi_acme_1042_dup",
                    [{"sku": "PRO-MONTHLY", "name": "Acme Cloud Pro Plan", "amount_cents": 14900}],
                    "Gateway webhook retried twice within 8 seconds; duplicate capture confirmed.",
                    now - timedelta(days=2),
                ),
                (
                    "acme-cloud",
                    "ORD-1043",
                    "CUST-1002",
                    "paid",
                    4900,
                    "USD",
                    "pi_acme_1043",
                    [{"sku": "STD-MONTHLY", "name": "Acme Cloud Standard Plan", "amount_cents": 4900}],
                    "Metered API usage: 1,240 requests (well below 10,000 threshold).",
                    now - timedelta(days=5),
                ),
                (
                    "acme-cloud",
                    "ORD-1044",
                    "CUST-1003",
                    "paid",
                    38000,
                    "USD",
                    "pi_acme_1044",
                    [
                        {"sku": "ENT-ADDON", "name": "Enterprise Analytics Add-on", "amount_cents": 33500},
                        {"sku": "STATIC-IP", "name": "Dedicated Static IP", "amount_cents": 4500},
                    ],
                    "Customer reported 9-day onboarding delay; outside 14-day standard window (22 days ago).",
                    now - timedelta(days=22),
                ),
                (
                    "acme-cloud",
                    "ORD-1045",
                    "CUST-1004",
                    "duplicate_charge",
                    125000,
                    "USD",
                    "pi_acme_1045_dup",
                    [{"sku": "ENT-ANNUAL", "name": "Enterprise Seat Expansion", "amount_cents": 125000}],
                    "Confirmed duplicate invoice capture > $500; requires finance_admin approval.",
                    now - timedelta(days=1),
                ),
                (
                    "acme-cloud",
                    "ORD-1046",
                    "CUST-1005",
                    "disputed",
                    29900,
                    "USD",
                    "pi_acme_1046_disp",
                    [{"sku": "PRO-TEAM", "name": "Acme Cloud Pro Team", "amount_cents": 29900}],
                    "Active Visa bank chargeback opened 3 days ago; DO NOT issue standard refund.",
                    now - timedelta(days=11),
                ),
                (
                    "acme-cloud",
                    "ORD-1047",
                    "CUST-1006",
                    "paid",
                    8900,
                    "USD",
                    "pi_acme_1047",
                    [{"sku": "STD-PLUS", "name": "Acme Cloud Standard Plus", "amount_cents": 8900}],
                    "Within 14 days, but customer has 4 refunds in the last 90 days.",
                    now - timedelta(days=4),
                ),
                (
                    "globex-retail",
                    "GLX-9001",
                    "GCUST-501",
                    "delivered",
                    22000,
                    "USD",
                    "pi_globex_9001",
                    [{"sku": "SMARTHUB-V3", "name": "Globex SmartHub v3", "amount_cents": 22000}],
                    "Opened box return requested after 10 days; no hardware defect.",
                    now - timedelta(days=10),
                ),
            ]
            for (
                t_slug,
                order_num,
                cust_ext,
                status,
                amount_cents,
                currency,
                pi_id,
                items,
                notes,
                purchased_at,
            ) in orders:
                cur.execute(
                    """
                    INSERT INTO orders (
                        tenant_id, order_number, customer_id, status, amount_cents,
                        currency, payment_intent_id, items_json, notes, purchased_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
                    ON CONFLICT (tenant_id, order_number) DO UPDATE SET
                        status = EXCLUDED.status,
                        amount_cents = EXCLUDED.amount_cents,
                        notes = EXCLUDED.notes,
                        items_json = EXCLUDED.items_json
                    """,
                    (
                        tenant_ids[t_slug],
                        order_num,
                        customer_ids[(t_slug, cust_ext)],
                        status,
                        amount_cents,
                        currency,
                        pi_id,
                        json.dumps(items),
                        notes,
                        purchased_at,
                    ),
                )

            # 5. RBAC Policy Documents & Initial Chunks (embeddings populated by RAG ingester)
            for item in POLICY_MANIFEST:
                filepath = POLICIES_DIR / item["filename"]
                raw_content = filepath.read_text(encoding="utf-8")
                content_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()
                tenant_id = tenant_ids[item["tenant_slug"]]

                cur.execute(
                    """
                    INSERT INTO documents (
                        tenant_id, doc_key, title, category, access_level,
                        source_path, content_hash, raw_content, metadata
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (tenant_id, doc_key) DO UPDATE SET
                        title = EXCLUDED.title,
                        category = EXCLUDED.category,
                        access_level = EXCLUDED.access_level,
                        content_hash = EXCLUDED.content_hash,
                        raw_content = EXCLUDED.raw_content,
                        updated_at = NOW()
                    RETURNING id
                    """,
                    (
                        tenant_id,
                        item["doc_key"],
                        item["title"],
                        item["category"],
                        item["access_level"],
                        str(filepath.relative_to(ROOT_DIR)).replace("\\", "/"),
                        content_hash,
                        raw_content,
                        json.dumps({"filename": item["filename"]}),
                    ),
                )
                doc_id = str(cur.fetchone()[0])

                sections = split_markdown_sections(raw_content)
                for idx, (heading, chunk_text) in enumerate(sections):
                    token_est = max(1, len(chunk_text.split()))
                    cur.execute(
                        """
                        INSERT INTO document_chunks (
                            document_id, tenant_id, access_level, chunk_index,
                            section_heading, content, token_count, metadata
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                        ON CONFLICT (document_id, chunk_index) DO UPDATE SET
                            access_level = EXCLUDED.access_level,
                            section_heading = EXCLUDED.section_heading,
                            content = EXCLUDED.content,
                            token_count = EXCLUDED.token_count
                        """,
                        (
                            doc_id,
                            tenant_id,
                            item["access_level"],
                            idx,
                            heading,
                            chunk_text,
                            token_est,
                            json.dumps({"doc_key": item["doc_key"], "title": item["title"]}),
                        ),
                    )

        conn.commit()
    print("Seed complete: tenants, users, customers, orders, and RBAC policy chunks loaded.")


if __name__ == "__main__":
    seed()
