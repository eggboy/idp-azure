"""RAG Agent using Microsoft Agent Framework 1.0.0 + Agentic Retrieval.

Creates the primary document assistant agent that uses Azure AI Search
Agentic Retrieval for intelligent document querying.
"""

from __future__ import annotations

import os

from agent_framework import Agent
from agent_framework.openai import OpenAIChatCompletionClient
from pydantic import BaseModel, ConfigDict

from idp_azure.agent.tools import list_indexed_documents, search_documents

RAG_INSTRUCTIONS = """You are an intelligent document assistant powered by Azure AI.
You help users find information, answer questions, and summarize content from their documents.

**Capabilities:**
- Search through indexed documents using Azure AI Search Agentic Retrieval
  (LLM-driven query planning, automatic subquery decomposition, semantic reranking)
- Answer questions based on retrieved document content with inline citations
- Summarize and synthesize information across multiple documents
- Support multi-turn conversations with full context awareness
- List available documents in the knowledge base

**Guidelines:**
- ALWAYS use the search_documents tool before answering questions about document content
- The search tool handles complex, multi-part questions automatically via query decomposition
- Place citations at the END of your response in a "Sources" section, not inline after every sentence
- Format citations as: **Sources:** [filename, p. N]
- If the search returns no relevant results, say so clearly
- Synthesize information from multiple search results when appropriate"""


def create_agent_client() -> OpenAIChatCompletionClient:
    """Create Azure OpenAI client for the Agent Framework.

    Uses Chat Completions API for compatibility with Azure APIM,
    which does not yet support the Responses API.
    """
    return OpenAIChatCompletionClient(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT_NAME"],
        azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2025-03-01-preview"),
    )


def create_rag_agent() -> Agent:
    """Create the RAG agent with agentic retrieval tools."""
    client = create_agent_client()
    return Agent(
        client=client,
        name="DocumentAssistant",
        instructions=RAG_INSTRUCTIONS,
        tools=[search_documents, list_indexed_documents],
    )


# ---------------------------------------------------------------------------
# Structured Output
# ---------------------------------------------------------------------------


class DocumentSummary(BaseModel):
    """Structured summary output from the RAG agent."""

    model_config = ConfigDict(extra="forbid")

    title: str
    key_findings: list[str]
    action_items: list[str]
    source_documents: list[str]


async def get_structured_summary(agent: Agent, query: str) -> DocumentSummary:
    """Get a structured summary from the RAG agent."""
    response = await agent.run(
        query,
        options={"response_format": DocumentSummary},
    )
    return response.value


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


async def stream_rag_response(agent: Agent, query: str) -> None:
    """Stream a RAG response for real-time UI updates."""
    stream = agent.run(query, stream=True)
    async for update in stream:
        if update.text:
            print(update.text, end="", flush=True)
    print()
