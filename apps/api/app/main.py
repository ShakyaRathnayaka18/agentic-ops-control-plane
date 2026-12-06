"""FastAPI entry point for Agentic Ops & MCP Control Plane."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.agent.llm import AgentLLMClient, GeminiAgentLLMClient
from app.agent.mcp_client import MCPClientProtocol, MCPHttpClient
from app.agent.service import AgentService
from app.config import Settings, get_settings
from app.db import Database
from app.rag.embeddings import EmbeddingClient, GeminiEmbeddingClient
from app.rag.reranker import Reranker, build_reranker
from app.rag.service import RAGService
from app.routers import agent, documents, health


def create_app(
    settings: Settings | None = None,
    init_db: bool = True,
    embedding_client: EmbeddingClient | None = None,
    reranker: Reranker | None = None,
    llm_client: AgentLLMClient | None = None,
    mcp_client: MCPClientProtocol | None = None,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        emb = embedding_client or GeminiEmbeddingClient(cfg)
        rr = reranker or build_reranker(cfg)
        llm = llm_client or GeminiAgentLLMClient(cfg)
        mcp = mcp_client or MCPHttpClient(cfg)
        if init_db:
            db = Database(cfg)
            await db.connect()
            rag_svc = RAGService(db=db, settings=cfg, embedding_client=emb, reranker=rr)
            agent_svc = AgentService(
                db=db,
                rag_service=rag_svc,
                settings=cfg,
                llm_client=llm,
                mcp_client=mcp,
            )
            await agent_svc.startup()
            app.state.db = db
            app.state.rag_service = rag_svc
            app.state.agent_service = agent_svc
            try:
                yield
            finally:
                await agent_svc.shutdown()
                await db.disconnect()
        else:
            agent_svc = AgentService(
                db=None,
                rag_service=None,
                settings=cfg,
                llm_client=llm,
                mcp_client=mcp,
            )
            await agent_svc.startup()
            app.state.db = None
            app.state.rag_service = None
            app.state.agent_service = agent_svc
            try:
                yield
            finally:
                await agent_svc.shutdown()

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(agent.router)
    return app


app = create_app()
