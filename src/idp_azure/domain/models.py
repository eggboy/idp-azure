"""Domain models (value objects and entities) shared across bounded contexts.

These models represent the core business concepts of the IDP pipeline and
carry no infrastructure dependencies.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path  # noqa: TC003 — Pydantic needs Path at runtime

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Value Objects
# ---------------------------------------------------------------------------


class AnalyzerChoice(StrEnum):
    """Which Azure service should process a given document."""

    CONTENT_UNDERSTANDING = "content_understanding"
    DOCUMENT_INTELLIGENCE = "document_intelligence"
    VISION = "vision"
    DIRECT_READ = "direct_read"


class FileType(StrEnum):
    """Recognised file type categories for routing and chunking decisions."""

    PDF = "pdf"
    DOCX = "docx"
    PPTX = "pptx"
    XLSX = "xlsx"
    CSV = "csv"
    HTML = "html"
    IMAGE = "image"
    TEXT = "text"
    MARKDOWN = "markdown"
    UNKNOWN = "unknown"

    @classmethod
    def from_suffix(cls, suffix: str) -> FileType:
        """Map a file extension (e.g. '.pdf') to a ``FileType``."""
        mapping: dict[str, FileType] = {
            ".pdf": cls.PDF,
            ".docx": cls.DOCX,
            ".pptx": cls.PPTX,
            ".xlsx": cls.XLSX,
            ".csv": cls.CSV,
            ".html": cls.HTML,
            ".htm": cls.HTML,
            ".png": cls.IMAGE,
            ".jpg": cls.IMAGE,
            ".jpeg": cls.IMAGE,
            ".tiff": cls.IMAGE,
            ".bmp": cls.IMAGE,
            ".txt": cls.TEXT,
            ".md": cls.MARKDOWN,
        }
        return mapping.get(suffix.lower(), cls.UNKNOWN)


# ---------------------------------------------------------------------------
# Entities
# ---------------------------------------------------------------------------


class DocumentMetadata(BaseModel):
    """Metadata describing a source document before processing."""

    file_path: Path
    file_type: FileType
    file_size_bytes: int = Field(ge=0)
    analyzer: AnalyzerChoice

    @property
    def file_name(self) -> str:
        return self.file_path.name

    @property
    def suffix(self) -> str:
        return self.file_path.suffix.lower()


class Chunk(BaseModel):
    """A single chunk produced by the chunking pipeline."""

    id: str
    text: str
    token_count: int = 0
    page_number: int = 0
    source_file: str = ""
    file_type: str = ""


class ExtractedDocument(BaseModel):
    """Result of the ingestion + extraction phase."""

    metadata: DocumentMetadata
    markdown: str = ""
    image_descriptions: list[str] = Field(default_factory=list)

    @property
    def full_content(self) -> str:
        """Combine structural markdown with any image descriptions.

        Image descriptions are interleaved at their page positions so
        the chunker keeps them near their surrounding text context.
        """
        from idp_azure.shared.content_assembly import interleave_image_descriptions

        if self.image_descriptions:
            return interleave_image_descriptions(self.markdown, self.image_descriptions)
        return self.markdown


class RetrievalResult(BaseModel):
    """Structured result from agentic retrieval."""

    content: str = ""
    references: list[dict] = Field(default_factory=list)
    activity: dict | None = None
