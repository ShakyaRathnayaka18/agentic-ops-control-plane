"""Typed application configuration via Pydantic Settings."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=("../../.env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "Agentic Ops & MCP Control Plane API"
    app_version: str = "0.1.0"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000"

    # Database
    database_url: str = "postgresql://ops_user:ops_password@localhost:5432/agentic_ops"
    db_pool_min_size: int = 1
    db_pool_max_size: int = 10

    # Google Gemini
    gemini_api_key: str = ""
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    gemini_judge_model: str = "gemini-3.5-flash"
    gemini_embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768

    # MCP Server
    mcp_server_url: str = "http://localhost:8001/mcp"
    mcp_internal_token: str = "dev-mcp-shared-secret-change-me"

    # Reranker
    reranker_provider: Literal["local_cross_encoder", "gemini_rerank", "none"] = "local_cross_encoder"
    reranker_model: str = "BAAI/bge-reranker-base"

    # Langfuse
    langfuse_enabled: bool = False
    langfuse_host: str = "http://localhost:3001"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
