"""Ingestion bounded context — document extraction via Azure services."""

from idp_azure.ingestion.content_understanding import (
    analyze_with_content_understanding,
    create_cu_client,
)
from idp_azure.ingestion.document_intelligence import (
    analyze_with_document_intelligence,
    create_di_client,
)
from idp_azure.ingestion.router import ingest_document, route_document
from idp_azure.ingestion.vision import analyze_with_vision, create_openai_client

__all__ = [
    "analyze_with_content_understanding",
    "analyze_with_document_intelligence",
    "analyze_with_vision",
    "create_cu_client",
    "create_di_client",
    "create_openai_client",
    "ingest_document",
    "route_document",
]
