"""Search & Retrieval bounded context — Azure AI Search with hybrid and agentic retrieval."""

from idp_azure.search.embeddings import create_embeddings
from idp_azure.search.index import create_search_index
from idp_azure.search.indexing import index_chunks
from idp_azure.search.knowledge import create_knowledge_base, create_knowledge_source
from idp_azure.search.retrieval import agentic_retrieve, hybrid_search

__all__ = [
    "agentic_retrieve",
    "create_embeddings",
    "create_knowledge_base",
    "create_knowledge_source",
    "create_search_index",
    "hybrid_search",
    "index_chunks",
]
