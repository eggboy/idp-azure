"""Domain-specific exceptions for the IDP pipeline.

Each bounded context raises these typed exceptions so callers can
distinguish recoverable from terminal failures without inspecting
raw Azure SDK errors.
"""

from __future__ import annotations


class IDPError(Exception):
    """Base exception for the IDP pipeline."""


# ---------------------------------------------------------------------------
# Ingestion errors
# ---------------------------------------------------------------------------


class IngestionError(IDPError):
    """A document could not be ingested."""


class UnsupportedFileTypeError(IngestionError):
    """The file type is not supported by any analyzer."""


class FileTooLargeError(IngestionError):
    """The document exceeds the maximum allowed size."""


class EmptyFileError(IngestionError):
    """The document is empty (zero bytes)."""


class ExtractionError(IngestionError):
    """The Azure service returned no content for the document."""


class AuthenticationError(IngestionError):
    """Azure API credentials are missing or invalid."""


# ---------------------------------------------------------------------------
# Chunking errors
# ---------------------------------------------------------------------------


class ChunkingError(IDPError):
    """Chunking a document failed."""


# ---------------------------------------------------------------------------
# Search / indexing errors
# ---------------------------------------------------------------------------


class IndexingError(IDPError):
    """Uploading chunks to the search index failed."""


class RetrievalError(IDPError):
    """Querying the knowledge base failed."""


# ---------------------------------------------------------------------------
# Agent errors
# ---------------------------------------------------------------------------


class AgentError(IDPError):
    """An error occurred within the RAG agent."""
