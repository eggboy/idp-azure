"""FastAPI application for the IDP Azure REST API.

Run with::

    uv run python src/idp_azure/api/app.py        # uses IDP_API_PORT (default 8000)
    # or:
    uv run uvicorn idp_azure.api.app:app --port ${IDP_API_PORT:-8000} --reload
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from idp_azure.api.models import HealthResponse
from idp_azure.domain.exceptions import (
    AuthenticationError,
    ChunkingError,
    IDPError,
    IndexingError,
    IngestionError,
    RetrievalError,
    UnsupportedFileTypeError,
)

load_dotenv()


# ---------------------------------------------------------------------------
# In-memory agent session store with TTL eviction
# ---------------------------------------------------------------------------

_SESSION_TTL_SECONDS = int(os.getenv("AGENT_SESSION_TTL", "3600"))


class _SessionEntry:
    __slots__ = ("last_accessed", "lock", "session")

    def __init__(self, session, lock):
        import time

        self.session = session
        self.lock = lock
        self.last_accessed = time.monotonic()

    def touch(self):
        import time

        self.last_accessed = time.monotonic()


class _AgentSessionStore:
    """Thread-safe, TTL-evicting store for AgentSession objects."""

    def __init__(self, ttl: int = _SESSION_TTL_SECONDS):
        self._sessions: dict[str, _SessionEntry] = {}
        self._ttl = ttl

    def get(self, session_id: str) -> _SessionEntry | None:
        self._evict()
        entry = self._sessions.get(session_id)
        if entry is not None:
            entry.touch()
        return entry

    def put(self, session_id: str, session, lock) -> _SessionEntry:
        self._evict()
        entry = _SessionEntry(session, lock)
        self._sessions[session_id] = entry
        return entry

    def _evict(self):
        import time

        now = time.monotonic()
        expired = [
            sid
            for sid, entry in self._sessions.items()
            if now - entry.last_accessed > self._ttl
        ]
        for sid in expired:
            del self._sessions[sid]


logging.basicConfig(
    level=getattr(logging, os.getenv("IDP_LOG_LEVEL", "INFO").upper(), logging.INFO),
    format="%(levelname)s:%(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise application services and agent at startup."""
    ingestion_service = None
    document_service = None
    query_service = None
    setup_service = None
    agent = None

    try:
        from idp_azure.application.ingestion_service import IngestionService

        ingestion_service = IngestionService()
        logger.info("IngestionService initialised")
    except Exception:
        logger.exception("Failed to create IngestionService")

    try:
        from idp_azure.application.document_service import DocumentService

        document_service = DocumentService()
        logger.info("DocumentService initialised")
    except Exception:
        logger.exception("Failed to create DocumentService")

    try:
        from idp_azure.application.query_service import QueryService

        query_service = QueryService()
        logger.info("QueryService initialised")
    except Exception:
        logger.exception("Failed to create QueryService")

    try:
        from idp_azure.application.setup_service import SetupService

        setup_service = SetupService()
        logger.info("SetupService initialised")
    except Exception:
        logger.exception("Failed to create SetupService")

    try:
        from idp_azure.agent.rag_agent import create_rag_agent

        agent = create_rag_agent()
        logger.info("RAG agent initialised")
    except Exception:
        logger.exception("Failed to create agent — /api/agent will return 503")

    app.state.ingestion_service = ingestion_service
    app.state.document_service = document_service
    app.state.query_service = query_service
    app.state.setup_service = setup_service
    app.state.agent = agent
    app.state.agent_sessions = _AgentSessionStore()
    yield


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    app = FastAPI(
        title="IDP Azure — REST API",
        description=(
            "Intelligent Document Processing pipeline REST API. "
            "Upload documents, query the knowledge base, and chat with the RAG agent."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # -- Exception handlers ---------------------------------------------------

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(request: Request, exc: RequestValidationError):
        logger.warning("Request validation failed: %s", exc.errors())
        return JSONResponse(
            status_code=422,
            content={"error": "ValidationError", "detail": exc.errors()},
        )

    @app.exception_handler(UnsupportedFileTypeError)
    async def handle_unsupported_file(request: Request, exc: UnsupportedFileTypeError):
        return JSONResponse(
            status_code=400,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(AuthenticationError)
    async def handle_auth_error(request: Request, exc: AuthenticationError):
        logger.error("Azure authentication failed: %s", exc)
        return JSONResponse(
            status_code=502,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(IngestionError)
    async def handle_ingestion_error(request: Request, exc: IngestionError):
        logger.error("Ingestion failed: %s", exc)
        return JSONResponse(
            status_code=502,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(ChunkingError)
    async def handle_chunking_error(request: Request, exc: ChunkingError):
        return JSONResponse(
            status_code=422,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(IndexingError)
    async def handle_indexing_error(request: Request, exc: IndexingError):
        return JSONResponse(
            status_code=502,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(RetrievalError)
    async def handle_retrieval_error(request: Request, exc: RetrievalError):
        return JSONResponse(
            status_code=502,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    @app.exception_handler(IDPError)
    async def handle_idp_error(request: Request, exc: IDPError):
        return JSONResponse(
            status_code=500,
            content={"error": type(exc).__name__, "detail": str(exc)},
        )

    # -- Health ---------------------------------------------------------------

    @app.get("/api/health", response_model=HealthResponse, tags=["health"])
    def health_check(request: Request) -> HealthResponse:
        """Check service readiness."""
        return HealthResponse(
            ingestion_ready=request.app.state.ingestion_service is not None,
            document_ready=request.app.state.document_service is not None,
            query_ready=request.app.state.query_service is not None,
            agent_ready=request.app.state.agent is not None,
        )

    # -- Routers --------------------------------------------------------------

    from idp_azure.api.routers.documents import router as documents_router
    from idp_azure.api.routers.query import router as query_router

    app.include_router(documents_router)
    app.include_router(query_router)

    return app


app = create_app()

if __name__ == "__main__":
    import os

    import uvicorn

    log_level = os.getenv("IDP_LOG_LEVEL", "info").lower()
    port = int(os.getenv("IDP_API_PORT", "8000"))
    uvicorn.run(
        "idp_azure.api.app:app",
        host="127.0.0.1",
        port=port,
        reload=True,
        log_level=log_level,
    )
