"""Typed configuration for the standalone MCP server."""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class MCPSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    service_name: str = "agentic-ops-mcp-server"
    service_version: str = "0.2.0"

    # Database
    database_url: str = "postgresql://ops_user:ops_password@localhost:5433/agentic_ops"
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10

    # Internal auth between FastAPI/LangGraph agent and MCP server
    mcp_internal_token: str = "dev-mcp-shared-secret-change-me"

    # n8n Refund Settlement Webhook
    n8n_refund_webhook_url: str = "http://localhost:5678/webhook/refund-settlement"
    n8n_webhook_secret: str = "dev-n8n-webhook-secret-change-me"
    n8n_retry_attempts: int = 3
    n8n_retry_base_seconds: float = 0.5
    n8n_timeout_seconds: float = 10.0


@lru_cache
def get_mcp_settings() -> MCPSettings:
    return MCPSettings()
