"""Application service for querying the search index."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from idp_azure.config import SearchMode, Settings, get_settings
from idp_azure.search.query_rewrite import build_search_texts, rewrite_query
from idp_azure.search.retrieval import agentic_retrieve, hybrid_search

if TYPE_CHECKING:
    from idp_azure.domain.models import RetrievalResult

logger = logging.getLogger(__name__)


class QueryService:
    """Query the search index via hybrid search or knowledge base retrieval.

    The active strategy is determined by ``settings.search.search_mode``
    (env var ``SEARCH_MODE``).  Defaults to **hybrid** search with
    semantic reranking and generative query rewriting.

    In hybrid mode, a pre-search query rewrite step resolves
    conversational coreferences (e.g. "What about that?") into
    standalone queries using conversation history.

    Usage::

        service = QueryService()
        result = service.query("What are the key financial metrics?")
        print(result.content, result.references)
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self._openai_client = None

    def _get_openai_client(self):
        """Lazy-init OpenAI client for query rewriting."""
        if self._openai_client is None:
            from idp_azure.ingestion.vision import create_openai_client

            self._openai_client = create_openai_client(self._settings.openai.endpoint)
        return self._openai_client

    def query(
        self,
        question: str,
        *,
        messages: list[dict] | None = None,
    ) -> RetrievalResult:
        """Query using the configured search mode.

        Args:
            question: The current user question.
            messages: Optional full conversation history as
                ``[{"role": …, "content": …}, …]``.  Used by the
                knowledge-base mode for multi-turn query planning.
                In hybrid mode only the last user message is used as
                the search query.

        Returns:
            A typed ``RetrievalResult`` with content and references.
        """
        mode = self._settings.search.search_mode

        if mode == SearchMode.KNOWLEDGE_BASE:
            return self._query_knowledge_base(question, messages=messages)

        return self._query_hybrid(question, messages=messages)

    def _query_hybrid(
        self,
        question: str,
        *,
        messages: list[dict] | None = None,
    ) -> RetrievalResult:
        """Execute hybrid search with pre-search query rewriting.

        The rewrite step resolves conversational coreferences and
        optionally expands short/ambiguous queries with keyword
        synonyms.  BM25 gets the expanded text; vector search and
        semantic reranking get the clean standalone query.
        """
        search_query = question
        if messages:
            for msg in reversed(messages):
                if msg.get("role") == "user" and msg.get("content"):
                    search_query = msg["content"]
                    break

        # Pre-search rewrite (only fires when heuristics detect need)
        try:
            rewrite_result = rewrite_query(
                query=search_query,
                client=self._get_openai_client(),
                deployment=self._settings.openai.query_planning_deployment,
                messages=messages,
            )
            bm25_text, semantic_text = build_search_texts(rewrite_result)
        except Exception:
            logger.warning("Query rewrite failed, using original query", exc_info=True)
            bm25_text = search_query
            semantic_text = search_query

        return hybrid_search(
            endpoint=self._settings.search.endpoint,
            index_name=self._settings.search.index_name,
            query=search_query,
            bm25_text=bm25_text,
            semantic_text=semantic_text,
        )

    def _query_knowledge_base(
        self,
        question: str,
        *,
        messages: list[dict] | None = None,
    ) -> RetrievalResult:
        """Execute agentic retrieval via knowledge base."""
        if messages is None:
            messages = [{"role": "user", "content": question}]

        return agentic_retrieve(
            endpoint=self._settings.search.endpoint,
            knowledge_base_name=self._settings.search.knowledge_base_name,
            messages=messages,
            include_references=True,
        )
