"""Index chunked documents into Azure AI Search.

Generates embeddings in batches, builds search documents, and uploads
them using the ``SearchIndexingBufferedSender`` for reliable delivery.
"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING

from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient, SearchIndexingBufferedSender
from pydantic import BaseModel, Field

from idp_azure.search.embeddings import create_embeddings_batched

if TYPE_CHECKING:
    from openai import AzureOpenAI

    from idp_azure.domain.models import Chunk

logger = logging.getLogger(__name__)


class SearchDocument(BaseModel):
    """A document ready for indexing into Azure AI Search.

    This is an infrastructure model owned by the search bounded context,
    not a shared domain concept.
    """

    id: str
    content: str
    original_content: str = ""
    content_vector: list[float] = Field(default_factory=list)
    source_file: str
    file_type: str
    chunk_index: int
    page_number: int = 0


def index_chunks(
    endpoint: str,
    index_name: str,
    openai_client: AzureOpenAI,
    chunks: list[Chunk],
    source_file: str,
    file_type: str,
    embedding_deployment: str = "text-embedding-3-large",
    enriched_texts: list[str] | None = None,
) -> int:
    """Index document chunks with embeddings into Azure AI Search.

    Args:
        enriched_texts: Optional list of contextually enriched texts (one per
            chunk).  When provided, ``content`` is set to the enriched text
            for better search relevance while ``original_content`` preserves
            the raw chunk text.

    Returns the number of documents indexed.
    """
    credential = DefaultAzureCredential()

    # Use enriched texts for embedding when available, raw text otherwise
    texts = enriched_texts if enriched_texts else [c.text for c in chunks]
    all_embeddings = create_embeddings_batched(openai_client, texts, embedding_deployment)

    # Build search documents
    documents: list[dict] = []
    for i, chunk in enumerate(chunks):
        doc_id = hashlib.sha256(f"{source_file}:{i}".encode()).hexdigest()[:32]
        content = enriched_texts[i] if enriched_texts else chunk.text
        documents.append(
            SearchDocument(
                id=doc_id,
                content=content,
                original_content=chunk.text,
                content_vector=all_embeddings[i],
                source_file=source_file,
                file_type=file_type,
                chunk_index=i,
                page_number=chunk.page_number,
            ).model_dump()
        )

    # Upload with buffered sender for reliability
    with SearchIndexingBufferedSender(
        endpoint=endpoint,
        index_name=index_name,
        credential=credential,
    ) as sender:
        sender.upload_documents(documents=documents)

    logger.info("Indexed %d chunks from %s.", len(documents), source_file)
    return len(documents)


def delete_document_chunks(
    endpoint: str,
    index_name: str,
    source_file: str,
) -> int:
    """Remove all chunks for a document from the search index.

    Call this before re-ingesting an updated document to avoid orphaned
    chunks.  Returns the number of chunks deleted.
    """
    credential = DefaultAzureCredential()
    search_client = SearchClient(
        endpoint=endpoint,
        index_name=index_name,
        credential=credential,
    )

    safe_name = source_file.replace("'", "''")
    results = search_client.search(
        search_text="*",
        filter=f"source_file eq '{safe_name}'",
        select=["id"],
        top=10000,
    )
    doc_ids = [{"id": r["id"]} for r in results]

    if doc_ids:
        search_client.delete_documents(doc_ids)

    logger.info("Deleted %d chunks for %s.", len(doc_ids), source_file)
    return len(doc_ids)
