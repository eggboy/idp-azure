"""Request and response schemas for the REST API."""

from __future__ import annotations

from pydantic import BaseModel, Field

# -- Health -------------------------------------------------------------------


class HealthResponse(BaseModel):
    status: str = "ok"
    ingestion_ready: bool
    document_ready: bool
    query_ready: bool
    agent_ready: bool


# -- Documents ----------------------------------------------------------------


class IngestResponse(BaseModel):
    source_file: str
    chunks_indexed: int


class DeleteResponse(BaseModel):
    source_file: str
    chunks_deleted: int


class PurgeResponse(BaseModel):
    chunks_deleted: int


class IndexedDocument(BaseModel):
    source_file: str
    chunk_count: int


class ListDocumentsResponse(BaseModel):
    documents: list[IndexedDocument]


# -- Query --------------------------------------------------------------------


class QueryRequest(BaseModel):
    question: str
    messages: list[dict] | None = Field(
        default=None,
        description=(
            "Full conversation history as [{role, content}, …]. "
            "When provided, 'question' is ignored and the knowledge base "
            "receives the complete thread for multi-turn query planning."
        ),
    )


class QueryReference(BaseModel):
    source_file: str = "unknown"
    page_number: int | str = "?"


class QueryResponse(BaseModel):
    content: str
    references: list[QueryReference]


# -- Agent --------------------------------------------------------------------


class AgentRequest(BaseModel):
    question: str
    session_id: str | None = Field(
        default=None,
        description=(
            "Session ID for multi-turn conversation continuity. "
            "Omit on first message; reuse the value returned in the "
            "SSE 'session' event for subsequent messages."
        ),
    )


class ErrorDetail(BaseModel):
    error: str
    detail: str
