"""Multi-agent workflows for complex document analysis.

Uses Microsoft Agent Framework ``SequentialBuilder`` to chain
specialised agents: Retriever → Analyzer → Writer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agent_framework import Agent
from agent_framework.orchestrations import SequentialBuilder

from idp_azure.agent.tools import search_documents

if TYPE_CHECKING:
    from agent_framework.openai import OpenAIChatCompletionClient


def create_document_workflow(client: OpenAIChatCompletionClient):
    """Create a multi-agent workflow for document analysis.

    1. Retriever agent — searches and retrieves relevant chunks
    2. Analyzer agent — analyses and synthesises the retrieved content
    3. Writer agent — formats the final response
    """
    retriever = Agent(
        client=client,
        name="Retriever",
        instructions=(
            "Search documents and retrieve the most relevant content. "
            "Use the search tool with specific, targeted queries."
        ),
        tools=[search_documents],
    )

    analyzer = Agent(
        client=client,
        name="Analyzer",
        instructions=(
            "Analyze the retrieved document content. Identify key themes, "
            "contradictions, and insights. Be thorough and precise."
        ),
    )

    writer = Agent(
        client=client,
        name="Writer",
        instructions=(
            "Format the analysis into a clear, well-structured response. "
            "Include source citations and organize by topic."
        ),
    )

    return SequentialBuilder(participants=[retriever, analyzer, writer]).build()
