"""Knowledge source and knowledge base management for Agentic Retrieval.

A *knowledge source* wraps a search index for use by a knowledge base.
A *knowledge base* orchestrates LLM-driven query planning, subquery
fan-out, semantic re-ranking, and optional answer synthesis.
"""

from __future__ import annotations

import logging

from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    AzureOpenAIVectorizerParameters,
    KnowledgeBase,
    KnowledgeBaseAzureOpenAIModel,
    KnowledgeRetrievalLowReasoningEffort,
    KnowledgeRetrievalOutputMode,
    KnowledgeSourceReference,
    SearchIndexFieldReference,
    SearchIndexKnowledgeSource,
    SearchIndexKnowledgeSourceParameters,
)

logger = logging.getLogger(__name__)


def create_knowledge_source(
    endpoint: str,
    index_name: str,
    knowledge_source_name: str = "idp-knowledge-source",
    admin_key: str | None = None,
) -> None:
    """Create a knowledge source wrapping the search index.

    ``source_data_fields`` specifies which fields appear in citation
    references.  We include human-readable fields only (not embeddings).
    """
    credential = AzureKeyCredential(admin_key) if admin_key else DefaultAzureCredential()
    index_client = SearchIndexClient(endpoint=endpoint, credential=credential)

    knowledge_source = SearchIndexKnowledgeSource(
        name=knowledge_source_name,
        description="Knowledge source for IDP document chunks",
        search_index_parameters=SearchIndexKnowledgeSourceParameters(
            search_index_name=index_name,
            source_data_fields=[
                SearchIndexFieldReference(name="id"),
                SearchIndexFieldReference(name="source_file"),
                SearchIndexFieldReference(name="page_number"),
            ],
        ),
    )

    index_client.create_or_update_knowledge_source(knowledge_source)
    logger.info("Knowledge source '%s' created/updated.", knowledge_source_name)


def create_knowledge_base(
    endpoint: str,
    aoai_endpoint: str,
    knowledge_base_name: str = "idp-knowledge-base",
    knowledge_source_name: str = "idp-knowledge-source",
    aoai_gpt_deployment: str = "gpt-5-mini",
    aoai_gpt_model: str = "gpt-5-mini",
    aoai_api_key: str | None = None,
    admin_key: str | None = None,
    output_mode: str = "ANSWER_SYNTHESIS",
) -> None:
    """Create a knowledge base for agentic retrieval.

    The knowledge base:
    - Uses an LLM (gpt-5-mini for AI Search compatibility) for query planning
    - Decomposes complex questions into focused subqueries
    - Runs subqueries in parallel with hybrid + semantic ranking
    - Optionally synthesizes answers with inline citations
    """
    credential = AzureKeyCredential(admin_key) if admin_key else DefaultAzureCredential()
    index_client = SearchIndexClient(endpoint=endpoint, credential=credential)

    aoai_params = AzureOpenAIVectorizerParameters(
        resource_url=aoai_endpoint,
        deployment_name=aoai_gpt_deployment,
        model_name=aoai_gpt_model,
        api_key=aoai_api_key,
    )

    mode = (
        KnowledgeRetrievalOutputMode.ANSWER_SYNTHESIS
        if output_mode == "ANSWER_SYNTHESIS"
        else KnowledgeRetrievalOutputMode.EXTRACTIVE_DATA
    )

    knowledge_base = KnowledgeBase(
        name=knowledge_base_name,
        description="IDP document knowledge base with agentic retrieval",
        models=[KnowledgeBaseAzureOpenAIModel(azure_open_ai_parameters=aoai_params)],
        knowledge_sources=[KnowledgeSourceReference(name=knowledge_source_name)],
        output_mode=mode,
        retrieval_instructions=(
            "Search the document knowledge base for relevant information. "
            "Documents may include PDFs, presentations, spreadsheets, and images."
        ),
        answer_instructions=(
            "Provide a concise and informative answer based on the retrieved documents. "
            "Always cite the source document and page number."
        ),
        retrieval_reasoning_effort=KnowledgeRetrievalLowReasoningEffort(),
    )

    index_client.create_or_update_knowledge_base(knowledge_base)
    logger.info("Knowledge base '%s' created/updated.", knowledge_base_name)
