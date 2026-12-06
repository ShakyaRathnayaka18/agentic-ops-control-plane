"""CLI utility to backfill 768d Gemini embeddings for all seeded documents across tenants.

Usage (from repo root):
    ./apps/api/.venv/Scripts/python.exe -m app.rag.backfill
"""

from __future__ import annotations

import asyncio
import sys

from app.auth import RequestContext, Role
from app.config import get_settings
from app.db import Database
from app.rag.embeddings import GeminiEmbeddingClient
from app.rag.service import RAGService


async def backfill_all_tenants(*, only_missing: bool = False) -> None:
    settings = get_settings()
    db = Database(settings)
    await db.connect()
    try:
        emb = GeminiEmbeddingClient(settings)
        rag = RAGService(db=db, settings=settings, embedding_client=emb)

        assert db.pool is not None
        async with db.pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("SELECT slug FROM tenants ORDER BY slug ASC")
            tenant_slugs = [str(row[0]) for row in await cur.fetchall()]

        total_docs = 0
        total_chunks = 0
        for slug in tenant_slugs:
            ctx = RequestContext(
                tenant_slug=slug,
                user_email=f"system-backfill@{slug}.internal",
                role=Role.FINANCE_ADMIN,
            )
            res = await rag.reindex_all(ctx, only_missing=only_missing)
            total_docs += res.documents_processed
            total_chunks += res.chunks_embedded
            print(
                f"[{slug}] embedded {res.chunks_embedded} chunks across "
                f"{res.documents_processed} documents: {', '.join(res.doc_keys) or '(none)'}"
            )

        print(
            f"Backfill complete: {total_chunks} chunks embedded across {total_docs} documents "
            f"using {settings.gemini_embedding_model} ({settings.embedding_dimensions}d)."
        )
    finally:
        await db.disconnect()


def main() -> None:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    only_missing = "--only-missing" in sys.argv[1:]
    asyncio.run(backfill_all_tenants(only_missing=only_missing))


if __name__ == "__main__":
    main()
