"""Application service for document management (list & delete)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient

from idp_azure.config import Settings, get_settings
from idp_azure.search.indexing import delete_document_chunks

logger = logging.getLogger(__name__)


@dataclass
class IndexedDocument:
    """Summary of a document in the search index."""

    source_file: str
    chunk_count: int


class DocumentService:
    """List and delete documents in the search index.

    Usage::

        service = DocumentService()
        docs = service.list_documents()
        service.delete("report.pdf")
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def list_documents(self) -> list[IndexedDocument]:
        """Return all indexed documents with their chunk counts."""
        credential = DefaultAzureCredential()
        search_client = SearchClient(
            endpoint=self._settings.search.endpoint,
            index_name=self._settings.search.index_name,
            credential=credential,
        )

        results = search_client.search(
            search_text="*",
            select=["source_file"],
            facets=["source_file"],
            top=0,
        )

        facets = results.get_facets()
        if "source_file" not in facets:
            return []

        return [IndexedDocument(source_file=f["value"], chunk_count=f["count"]) for f in facets["source_file"]]

    def delete(self, source_file: str) -> int:
        """Remove all chunks for a document. Returns the number deleted."""
        return delete_document_chunks(
            endpoint=self._settings.search.endpoint,
            index_name=self._settings.search.index_name,
            source_file=source_file,
        )

    def delete_all(self) -> int:
        """Remove all documents from the search index. Returns the total deleted."""
        credential = DefaultAzureCredential()
        search_client = SearchClient(
            endpoint=self._settings.search.endpoint,
            index_name=self._settings.search.index_name,
            credential=credential,
        )

        total = 0
        while True:
            results = search_client.search(
                search_text="*",
                select=["id"],
                top=1000,
            )
            doc_ids = [{"id": r["id"]} for r in results]
            if not doc_ids:
                break
            search_client.delete_documents(doc_ids)
            total += len(doc_ids)

        logger.info("Purged %d documents from index %s.", total, self._settings.search.index_name)
        return total
