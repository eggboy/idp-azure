"""Agent tools — function tools exposed to the RAG agent.

Each tool is a self-contained function decorated with ``@tool`` that the
agent can call during a conversation to search or inspect the knowledge
base.  Tools delegate to application services rather than calling Azure
SDKs directly.
"""

from __future__ import annotations

from typing import Annotated

from agent_framework import tool
from pydantic import Field

from idp_azure.application.document_service import DocumentService
from idp_azure.application.query_service import QueryService

# Application services shared by all tool invocations within the process.
# Initialised once at module level (same lifetime as the agent).
_query_service = QueryService()
_document_service = DocumentService()


@tool
def search_documents(
    query: Annotated[
        str,
        Field(
            description=(
                "A fully standalone search query — must make sense without "
                "any conversation context. Always include resolved entity "
                "names, timeframes, and specifics instead of pronouns like "
                "'it', 'they', or 'that'."
            )
        ),
    ],
) -> str:
    """Search the document index using the configured search mode (hybrid or knowledge base).

    Uses the SEARCH_MODE setting to determine the retrieval strategy.
    In hybrid mode: keyword + vector + semantic reranking + query rewriting.
    In knowledge base mode: LLM-powered query planning with agentic retrieval.

    IMPORTANT: The query must be self-contained. Do NOT use pronouns or
    references to previous conversation turns. Instead of "What about it?",
    write "What are the financial results for Division B in Q3 2024?"
    """
    result = _query_service.query(query)

    content = result.content or "No results found."

    if result.references:
        content += "\n\n**Sources:**\n"
        for ref in result.references:
            src = ref.get("source_data", {})
            source_file = src.get("source_file", "unknown") if isinstance(src, dict) else "unknown"
            page = src.get("page_number", "?") if isinstance(src, dict) else "?"
            content += f"- {source_file} (page {page})\n"

    return content


@tool
def list_indexed_documents() -> str:
    """List all documents currently indexed in the knowledge base."""
    docs = _document_service.list_documents()

    if not docs:
        return "No documents indexed."

    lines = [f"- {d.source_file} ({d.chunk_count} chunks)" for d in docs]
    return "**Indexed Documents:**\n" + "\n".join(lines)
