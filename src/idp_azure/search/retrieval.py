"""Search retrieval — hybrid search and agentic (knowledge base) retrieval.

Two retrieval strategies are available:

* **Hybrid search** (default): Uses ``SearchClient.search()`` with keyword
  (BM25), vector, and semantic reranking.  Query rewriting (conversational
  reformulation + keyword expansion) is handled by the custom
  ``query_rewrite`` module *before* the search call — not by Azure AI
  Search's built-in generative rewrite.
* **Knowledge base**: Uses ``KnowledgeBaseRetrievalClient`` for LLM-driven
  query planning, subquery fan-out, and optional answer synthesis.

The active strategy is controlled by the ``SEARCH_MODE`` environment variable.
"""

from __future__ import annotations

import logging

from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.knowledgebases import KnowledgeBaseRetrievalClient
from azure.search.documents.knowledgebases.models import (
    KnowledgeBaseMessage,
    KnowledgeBaseMessageTextContent,
    KnowledgeBaseRetrievalRequest,
    SearchIndexKnowledgeSourceParams,
)
from azure.search.documents.models import (
    QueryType,
    VectorizableTextQuery,
)

from idp_azure.config import get_settings
from idp_azure.domain.models import RetrievalResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hybrid search (keyword + vector + semantic rerank)
# ---------------------------------------------------------------------------


def hybrid_search(
    endpoint: str,
    index_name: str,
    query: str,
    *,
    bm25_text: str | None = None,
    semantic_text: str | None = None,
    top: int = 10,
    vector_k: int = 50,
    semantic_configuration: str = "default",
) -> RetrievalResult:
    """Perform hybrid search with semantic reranking.

    Combines three retrieval signals in a single request:

    1. **Keyword (BM25)** — full-text search on ``content``.
    2. **Vector** — ``VectorizableTextQuery`` sent to the integrated
       vectorizer so no manual embedding call is needed.
    3. **Semantic reranking** — a cross-encoder reranker rescores the
       fused result set for higher relevance.

    Query rewriting (coreference resolution, keyword expansion) is
    handled upstream by ``search.query_rewrite`` before this function
    is called.  The caller provides separate texts for BM25 (possibly
    expanded) and vector/semantic (clean standalone query).

    Args:
        endpoint: Azure AI Search endpoint.
        index_name: Name of the search index.
        query: Natural-language search query (used as default for all
            channels when ``bm25_text``/``semantic_text`` are not set).
        bm25_text: Optional expanded text for BM25 keyword search
            (may include synonym expansions for broader recall).
        semantic_text: Optional clean query for vector search and
            semantic reranking (no expansions — keeps precision).
        top: Number of results to return.
        vector_k: Number of nearest neighbors for the vector query.
        semantic_configuration: Semantic configuration name on the index.

    Returns:
        A ``RetrievalResult`` with concatenated chunk content and
        source references.
    """
    search_text = bm25_text or query
    vector_text = semantic_text or query
    reranker_text = semantic_text or query

    settings = get_settings()
    admin_key = settings.search.admin_key
    credential = AzureKeyCredential(admin_key) if admin_key else DefaultAzureCredential()

    client = SearchClient(
        endpoint=endpoint,
        index_name=index_name,
        credential=credential,
    )

    vector_query = VectorizableTextQuery(
        text=vector_text,
        k=vector_k,
        fields="content_vector",
    )

    results = client.search(
        search_text=search_text,
        vector_queries=[vector_query],
        query_type=QueryType.SEMANTIC,
        semantic_configuration_name=semantic_configuration,
        semantic_query=reranker_text,
        top=top,
        select="id,content,original_content,source_file,page_number",
    )

    content_parts: list[str] = []
    references: list[dict] = []

    for doc in results:
        chunk_text = doc.get("original_content") or doc.get("content", "")
        if chunk_text:
            content_parts.append(chunk_text)

        references.append(
            {
                "id": doc.get("id", ""),
                "source_data": {
                    "source_file": doc.get("source_file", "unknown"),
                    "page_number": doc.get("page_number", 0),
                },
                "reranker_score": doc.get("@search.reranker_score"),
                "doc_key": doc.get("id", ""),
            }
        )

    return RetrievalResult(
        content="\n\n---\n\n".join(content_parts) if content_parts else "",
        references=references,
    )


# ---------------------------------------------------------------------------
# Agentic retrieval (knowledge base)
# ---------------------------------------------------------------------------


def agentic_retrieve(
    endpoint: str,
    knowledge_base_name: str,
    messages: list[dict],
    knowledge_source_name: str = "idp-knowledge-source",
    include_references: bool = True,
    include_activity: bool = False,
) -> RetrievalResult:
    """Perform agentic retrieval with conversational context.

    The knowledge base:
    1. Analyzes the full conversation thread to infer intent
    2. Decomposes compound questions into focused subqueries
    3. Runs subqueries concurrently (hybrid: text + vector + semantic reranking)
    4. Returns unified content with source citations

    Args:
        endpoint: Azure AI Search endpoint.
        knowledge_base_name: Name of the knowledge base.
        messages: Conversation history as ``[{"role": …, "content": …}]``.
        knowledge_source_name: Name of the knowledge source to query.
        include_references: Include source document references in result.
        include_activity: Include query execution details in result.

    Returns:
        A ``RetrievalResult`` with content, references, and optional activity.
    """
    settings = get_settings()
    admin_key = settings.search.admin_key
    credential = AzureKeyCredential(admin_key) if admin_key else DefaultAzureCredential()
    client = KnowledgeBaseRetrievalClient(
        endpoint=endpoint,
        knowledge_base_name=knowledge_base_name,
        credential=credential,
    )

    # Convert messages to KB format (exclude system messages)
    kb_messages = [
        KnowledgeBaseMessage(
            role=m["role"],
            content=[KnowledgeBaseMessageTextContent(text=m["content"])],
        )
        for m in messages
        if m["role"] != "system"
    ]

    request = KnowledgeBaseRetrievalRequest(
        messages=kb_messages,
        knowledge_source_params=[
            SearchIndexKnowledgeSourceParams(
                knowledge_source_name=knowledge_source_name,
                include_references=include_references,
                include_reference_source_data=True,
                always_query_source=True,
            ),
        ],
        include_activity=include_activity,
    )

    result = client.retrieve(retrieval_request=request)

    # Extract content from response messages
    content_parts: list[str] = []
    if result.response:
        for msg in result.response:
            if msg.content:
                for part in msg.content:
                    if hasattr(part, "text"):
                        content_parts.append(part.text)

    references: list[dict] = []
    if include_references and result.references:
        references = [
            {
                "id": getattr(ref, "id", ""),
                "source_data": getattr(ref, "source_data", {}),
                "reranker_score": getattr(ref, "reranker_score", None),
                "doc_key": getattr(ref, "doc_key", ""),
            }
            for ref in result.references
        ]

    activity = None
    if include_activity and result.activity:
        activity = result.activity

    return RetrievalResult(
        content="\n".join(content_parts) if content_parts else "",
        references=references,
        activity=activity,
    )
