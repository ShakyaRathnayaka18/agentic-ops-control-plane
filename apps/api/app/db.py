"""Async PostgreSQL connection pool management."""

from __future__ import annotations

import logging
from typing import Any

from psycopg_pool import AsyncConnectionPool

from app.config import Settings

logger = logging.getLogger(__name__)


class Database:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.pool: AsyncConnectionPool | None = None

    async def connect(self) -> None:
        self.pool = AsyncConnectionPool(
            conninfo=self._settings.database_url,
            min_size=self._settings.db_pool_min_size,
            max_size=self._settings.db_pool_max_size,
            open=False,
        )
        await self.pool.open(wait=False)
        logger.info("PostgreSQL async pool initialized.")

    async def disconnect(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
            logger.info("PostgreSQL async pool closed.")

    async def check_health(self) -> dict[str, Any]:
        if self.pool is None:
            return {"connected": False, "pgvector_enabled": False, "error": "Pool not initialized"}
        try:
            async with self.pool.connection(timeout=3.0) as conn, conn.cursor() as cur:
                await cur.execute(
                    "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector'"
                )
                row = await cur.fetchone()
                return {
                    "connected": True,
                    "pgvector_enabled": row is not None,
                    "pgvector_version": row[1] if row else None,
                }
        except Exception as exc:  # noqa: BLE001
            return {
                "connected": False,
                "pgvector_enabled": False,
                "error": str(exc),
            }
