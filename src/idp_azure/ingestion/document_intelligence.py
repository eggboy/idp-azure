"""Complementary ingestion using Azure Document Intelligence.

Provides superior layout analysis and table-structure extraction.
Use it when you need fine-grained structural metadata or form-field
extraction that Content Understanding doesn't cover.
"""

from __future__ import annotations

import logging
from pathlib import Path

from azure.ai.documentintelligence import DocumentIntelligenceClient
from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential

from idp_azure.shared.resilience import retry_on_transient

logger = logging.getLogger(__name__)


def create_di_client(
    endpoint: str,
    key: str | None = None,
) -> DocumentIntelligenceClient:
    """Create an Azure Document Intelligence client."""
    credential = AzureKeyCredential(key) if key else DefaultAzureCredential()
    return DocumentIntelligenceClient(endpoint=endpoint, credential=credential)


@retry_on_transient()
def analyze_with_document_intelligence(
    client: DocumentIntelligenceClient,
    file_path: Path,
    model_id: str = "prebuilt-layout",
) -> str:
    """Analyze a document with the layout model for structured extraction.

    Returns markdown output with tables, headings, and structural elements.
    """
    with open(file_path, "rb") as f:
        poller = client.begin_analyze_document(
            model_id=model_id,
            body=f,
            content_type="application/octet-stream",
            output_content_format="markdown",
        )
    result = poller.result()

    for table in result.tables or []:
        logger.info("Table: %d rows × %d columns", table.row_count, table.column_count)

    return result.content
