"""Query and agent endpoints — search retrieval + RAG agent streaming."""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from fastapi import APIRouter, Request
from sse_starlette.sse import EventSourceResponse

from idp_azure.api.dependencies import AgentDep, QueryDep
from idp_azure.api.models import AgentRequest, QueryReference, QueryRequest, QueryResponse

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

router = APIRouter(prefix="/api", tags=["query"])


@router.post(
    "/query",
    response_model=QueryResponse,
)
def query_knowledge_base(body: QueryRequest, query_service: QueryDep) -> QueryResponse:
    """Query the search index (hybrid or knowledge base, based on SEARCH_MODE)."""
    result = query_service.query(body.question, messages=body.messages)

    references = []
    for ref in result.references:
        src = ref.get("source_data", {})
        if isinstance(src, dict):
            references.append(
                QueryReference(
                    source_file=src.get("source_file", "unknown"),
                    page_number=src.get("page_number", "?"),
                )
            )

    return QueryResponse(
        content=result.content,
        references=references,
    )


@router.post(
    "/agent",
    responses={200: {"description": "SSE stream of agent response tokens"}},
)
async def run_agent(body: AgentRequest, agent: AgentDep, request: Request) -> EventSourceResponse:
    """Run the RAG agent and stream the response via Server-Sent Events.

    Sessions are reused across requests for multi-turn conversation
    continuity.  On the first request (no ``session_id``), a new
    session is created and its ID is emitted as an initial ``session``
    SSE event.

    Events emitted:
    - ``event: session`` — ``{"session_id": "…"}`` (always first)
    - ``event: token``   — a chunk of the response text
    - ``event: done``    — signals the stream is complete
    - ``event: error``   — an error occurred during processing
    """
    store = request.app.state.agent_sessions

    # Resolve or create an agent session
    if body.session_id:
        entry = store.get(body.session_id)
        if entry is None:
            return EventSourceResponse(
                _error_stream(
                    "SessionExpired",
                    f"Session '{body.session_id}' not found or expired. "
                    "Start a new conversation by omitting session_id.",
                ),
            )
        session_id = body.session_id
    else:
        fw_session = agent.create_session()
        session_id = fw_session.session_id
        entry = store.put(session_id, fw_session, asyncio.Lock())

    async def _stream() -> AsyncIterator[dict]:
        yield {"event": "session", "data": json.dumps({"session_id": session_id})}
        async with entry.lock:
            try:
                stream = agent.run(body.question, session=entry.session, stream=True)
                async for update in stream:
                    if update.text:
                        yield {"event": "token", "data": update.text}
                yield {"event": "done", "data": json.dumps({"status": "complete"})}
            except Exception as exc:
                yield {
                    "event": "error",
                    "data": json.dumps({"error": type(exc).__name__, "detail": str(exc)}),
                }

    return EventSourceResponse(_stream())


async def _error_stream(error: str, detail: str) -> AsyncIterator[dict]:
    """Yield a single SSE error event."""
    yield {
        "event": "error",
        "data": json.dumps({"error": error, "detail": detail}),
    }
