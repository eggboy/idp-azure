"""Intelligent document routing to the optimal Azure service.

The router inspects the file extension and selects the best analyzer.
It also validates file-size constraints before any network call.
"""

from __future__ import annotations

import logging
from pathlib import Path

from idp_azure.domain.exceptions import (
    EmptyFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from idp_azure.domain.models import AnalyzerChoice, DocumentMetadata, FileType

logger = logging.getLogger(__name__)

MAX_FILE_SIZE = 200 * 1024 * 1024  # 200 MB

# Extension → preferred analyzer
FORMAT_ROUTING: dict[str, AnalyzerChoice] = {
    # Complex document formats → Content Understanding (primary)
    ".pdf": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".docx": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".pptx": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".xlsx": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".csv": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".html": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".htm": AnalyzerChoice.CONTENT_UNDERSTANDING,
    # Images → Content Understanding (built-in OCR), fallback to Vision
    ".png": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".jpg": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".jpeg": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".tiff": AnalyzerChoice.CONTENT_UNDERSTANDING,
    ".bmp": AnalyzerChoice.CONTENT_UNDERSTANDING,
    # Plain text formats → direct read (no API needed)
    ".txt": AnalyzerChoice.DIRECT_READ,
    ".md": AnalyzerChoice.DIRECT_READ,
}

SUPPORTED_EXTENSIONS = set(FORMAT_ROUTING.keys())


def route_document(file_path: Path) -> AnalyzerChoice:
    """Determine the best analyzer for a given document."""
    suffix = file_path.suffix.lower()
    if suffix not in FORMAT_ROUTING:
        raise UnsupportedFileTypeError(f"Unsupported file type '{suffix}' for {file_path.name}")
    return FORMAT_ROUTING[suffix]


def validate_file(file_path: Path) -> DocumentMetadata:
    """Validate a file and return its metadata.

    Raises:
        FileNotFoundError: If the file does not exist.
        EmptyFileError: If the file has zero bytes.
        FileTooLargeError: If the file exceeds 200 MB.
        UnsupportedFileTypeError: If the extension is not supported.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    file_size = file_path.stat().st_size
    if file_size == 0:
        raise EmptyFileError(f"File {file_path.name} is empty")
    if file_size > MAX_FILE_SIZE:
        raise FileTooLargeError(
            f"File {file_path.name} ({file_size / 1024 / 1024:.0f} MB) "
            f"exceeds maximum size of {MAX_FILE_SIZE / 1024 / 1024:.0f} MB"
        )

    analyzer = route_document(file_path)
    file_type = FileType.from_suffix(file_path.suffix)

    return DocumentMetadata(
        file_path=file_path,
        file_type=file_type,
        file_size_bytes=file_size,
        analyzer=analyzer,
    )


def ingest_document(
    file_path: Path,
    cu_client,
    di_client=None,
    vision_client=None,
) -> str:
    """Ingest a document using the optimal Azure service.

    Callers must call :func:`validate_file` first.

    Returns extracted markdown content.
    """
    choice = route_document(file_path)

    if choice == AnalyzerChoice.DIRECT_READ:
        logger.info("Direct-reading %s (plain text)", file_path.name)
        return file_path.read_text(encoding="utf-8", errors="replace")

    if choice == AnalyzerChoice.DOCUMENT_INTELLIGENCE:
        if di_client:
            logger.info("Routing %s to Document Intelligence", file_path.name)
            from idp_azure.ingestion.document_intelligence import (
                analyze_with_document_intelligence,
            )

            return analyze_with_document_intelligence(di_client, file_path)
        logger.warning(
            "Document Intelligence selected for %s but no client configured — falling back to Content Understanding",
            file_path.name,
        )

    if choice == AnalyzerChoice.VISION:
        if vision_client:
            logger.info("Routing %s to Vision", file_path.name)
            from idp_azure.ingestion.vision import analyze_with_vision

            return analyze_with_vision(vision_client, file_path)
        logger.warning(
            "Vision selected for %s but no client configured — falling back to Content Understanding",
            file_path.name,
        )

    logger.info("Routing %s to Content Understanding", file_path.name)
    from idp_azure.ingestion.content_understanding import (
        analyze_with_content_understanding,
    )

    return analyze_with_content_understanding(cu_client, file_path)
