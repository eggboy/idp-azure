"""Document ingestion using Azure Content Understanding.

Azure Content Understanding is the *primary* document analyzer.
It supports all major document types and outputs structured markdown
with tables, pages, and content metadata.

Two public extraction functions are provided:

* ``analyze_with_content_understanding`` — returns only the markdown
  string (backward-compatible, used by the router and other callers).
* ``analyze_document_content`` — returns the full ``DocumentContent``
  object including paragraph roles, figures, tables, and other
  structural metadata needed for noise filtering and figure triage.
"""

from __future__ import annotations

import logging
from pathlib import Path

from azure.ai.contentunderstanding import ContentUnderstandingClient
from azure.ai.contentunderstanding.models import (
    AnalysisResult,
    ContentAnalyzer,
    ContentAnalyzerConfig,
    DocumentContent,
)
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import ClientAuthenticationError, ResourceNotFoundError
from azure.identity import DefaultAzureCredential

from idp_azure.domain.exceptions import AuthenticationError, ExtractionError
from idp_azure.shared.resilience import retry_on_transient

logger = logging.getLogger(__name__)

CUSTOM_ANALYZER_ID = "idp-documentSearch"


def create_cu_client(
    endpoint: str,
    key: str | None = None,
) -> ContentUnderstandingClient:
    """Create an Azure Content Understanding client.

    Uses API-key auth when *key* is provided, otherwise falls back
    to ``DefaultAzureCredential`` (Managed Identity, Azure CLI, etc.).
    """
    credential = AzureKeyCredential(key) if key else DefaultAzureCredential()
    return ContentUnderstandingClient(endpoint=endpoint, credential=credential)


def _analyze_binary(
    client: ContentUnderstandingClient,
    file_path: Path,
    analyzer_id: str,
) -> DocumentContent:
    """Shared analysis logic returning the first ``DocumentContent``."""
    with open(file_path, "rb") as f:
        try:
            poller = client.begin_analyze_binary(
                analyzer_id=analyzer_id,
                binary_input=f.read(),
            )
        except ClientAuthenticationError as exc:
            raise AuthenticationError(
                "Content Understanding API key is invalid or the subscription is "
                "inactive. Please check CONTENTUNDERSTANDING_KEY in your .env file."
            ) from exc
    result: AnalysisResult = poller.result()

    if not result.contents:
        raise ExtractionError(f"No content extracted from {file_path}")

    content = result.contents[0]

    if isinstance(content, DocumentContent):
        logger.info(
            "Analyzed %s: %s, pages %d\u2013%d, %d tables, %d paragraphs, %d figures",
            file_path.name,
            content.mime_type or "unknown",
            content.start_page_number,
            content.end_page_number,
            len(content.tables) if content.tables else 0,
            len(content.paragraphs) if content.paragraphs else 0,
            len(content.figures) if content.figures else 0,
        )

    return content


@retry_on_transient()
def analyze_with_content_understanding(
    client: ContentUnderstandingClient,
    file_path: Path,
    analyzer_id: str = "prebuilt-documentSearch",
) -> str:
    """Analyze a document and return markdown output.

    Supports: PDF, DOCX, PPTX, XLSX, images (PNG, JPEG, TIFF, BMP),
    HTML, TXT, CSV, and more.

    Raises:
        ExtractionError: If the service returns no content.
    """
    content = _analyze_binary(client, file_path, analyzer_id)
    return content.markdown or ""


@retry_on_transient()
def analyze_document_content(
    client: ContentUnderstandingClient,
    file_path: Path,
    analyzer_id: str = "prebuilt-documentSearch",
) -> DocumentContent:
    """Analyze a document and return the full ``DocumentContent``.

    Unlike :func:`analyze_with_content_understanding` this preserves
    structural metadata (paragraph roles, figures, tables) needed by
    noise filtering and figure triage.

    Raises:
        ExtractionError: If the service returns no content.
    """
    return _analyze_binary(client, file_path, analyzer_id)


def ensure_custom_analyzer(
    client: ContentUnderstandingClient,
    analyzer_id: str = CUSTOM_ANALYZER_ID,
) -> str:
    """Create the IDP custom analyzer if it doesn't already exist.

    The custom analyzer extends ``prebuilt-document`` with figure
    analysis, figure descriptions, and detailed layout elements
    (paragraphs with roles, figures with kinds).

    Returns the analyzer ID.
    """
    try:
        existing = client.get_analyzer(analyzer_id)
        if existing:
            logger.info("Custom analyzer '%s' already exists", analyzer_id)
            return analyzer_id
    except ResourceNotFoundError:
        pass

    logger.info("Creating custom analyzer '%s'…", analyzer_id)
    analyzer = ContentAnalyzer(
        base_analyzer_id="prebuilt-document",
        config=ContentAnalyzerConfig(
            enable_figure_analysis=True,
            enable_figure_description=True,
            enable_layout=True,
            enable_ocr=True,
            return_details=True,
        ),
        description="IDP document analyzer with figure analysis and layout details",
    )
    poller = client.begin_create_analyzer(analyzer_id, analyzer)
    poller.result()
    logger.info("Custom analyzer '%s' created", analyzer_id)
    return analyzer_id
