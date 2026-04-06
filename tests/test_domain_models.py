"""Tests for domain models — pure logic, no Azure dependencies."""

from __future__ import annotations

from pathlib import Path

import pytest

from idp_azure.domain.models import (
    AnalyzerChoice,
    Chunk,
    DocumentMetadata,
    ExtractedDocument,
    FileType,
    RetrievalResult,
)


class TestFileType:
    """Tests for FileType.from_suffix."""

    @pytest.mark.parametrize(
        ("suffix", "expected"),
        [
            (".pdf", FileType.PDF),
            (".docx", FileType.DOCX),
            (".pptx", FileType.PPTX),
            (".xlsx", FileType.XLSX),
            (".csv", FileType.CSV),
            (".html", FileType.HTML),
            (".htm", FileType.HTML),
            (".png", FileType.IMAGE),
            (".jpg", FileType.IMAGE),
            (".jpeg", FileType.IMAGE),
            (".tiff", FileType.IMAGE),
            (".bmp", FileType.IMAGE),
            (".txt", FileType.TEXT),
            (".md", FileType.MARKDOWN),
        ],
    )
    def test_from_suffix_known(self, suffix: str, expected: FileType):
        assert FileType.from_suffix(suffix) == expected

    def test_from_suffix_unknown(self):
        assert FileType.from_suffix(".xyz") == FileType.UNKNOWN

    def test_from_suffix_case_insensitive(self):
        assert FileType.from_suffix(".PDF") == FileType.PDF
        assert FileType.from_suffix(".Docx") == FileType.DOCX

    def test_enum_values_are_strings(self):
        assert FileType.PDF == "pdf"
        assert FileType.IMAGE == "image"


class TestChunk:
    """Tests for Chunk model."""

    def test_defaults(self):
        chunk = Chunk(id="abc", text="hello")
        assert chunk.token_count == 0
        assert chunk.page_number == 0
        assert chunk.source_file == ""
        assert chunk.file_type == ""

    def test_full_construction(self):
        chunk = Chunk(
            id="c1",
            text="some text",
            token_count=42,
            page_number=3,
            source_file="report.pdf",
            file_type="pdf",
        )
        assert chunk.id == "c1"
        assert chunk.token_count == 42
        assert chunk.page_number == 3


class TestDocumentMetadata:
    """Tests for DocumentMetadata value object."""

    def test_file_name_property(self):
        meta = DocumentMetadata(
            file_path=Path("/docs/report.pdf"),
            file_type=FileType.PDF,
            file_size_bytes=1024,
            analyzer=AnalyzerChoice.CONTENT_UNDERSTANDING,
        )
        assert meta.file_name == "report.pdf"

    def test_suffix_property(self):
        meta = DocumentMetadata(
            file_path=Path("/docs/report.PDF"),
            file_type=FileType.PDF,
            file_size_bytes=1024,
            analyzer=AnalyzerChoice.CONTENT_UNDERSTANDING,
        )
        assert meta.suffix == ".pdf"

    def test_file_size_must_be_non_negative(self):
        with pytest.raises(ValueError, match="greater than or equal to 0"):
            DocumentMetadata(
                file_path=Path("test.pdf"),
                file_type=FileType.PDF,
                file_size_bytes=-1,
                analyzer=AnalyzerChoice.CONTENT_UNDERSTANDING,
            )


class TestExtractedDocument:
    """Tests for ExtractedDocument entity."""

    def test_full_content_without_images(self):
        meta = DocumentMetadata(
            file_path=Path("test.pdf"),
            file_type=FileType.PDF,
            file_size_bytes=100,
            analyzer=AnalyzerChoice.CONTENT_UNDERSTANDING,
        )
        doc = ExtractedDocument(metadata=meta, markdown="# Title\nSome content")
        assert doc.full_content == "# Title\nSome content"

    def test_full_content_with_images(self):
        meta = DocumentMetadata(
            file_path=Path("test.pdf"),
            file_type=FileType.PDF,
            file_size_bytes=100,
            analyzer=AnalyzerChoice.CONTENT_UNDERSTANDING,
        )
        doc = ExtractedDocument(
            metadata=meta,
            markdown="# Title\n\n<!-- PageBreak -->\n\nPage 2 text",
            image_descriptions=["### Figure from Page 1\n\nA bar chart showing Q3 revenue"],
        )
        content = doc.full_content
        assert "# Title" in content
        assert "A bar chart showing Q3 revenue" in content
        # Image description should be interleaved near page 1, not appended
        idx_chart = content.index("A bar chart")
        idx_break = content.index("<!-- PageBreak -->")
        assert idx_chart < idx_break


class TestRetrievalResult:
    """Tests for RetrievalResult model."""

    def test_defaults(self):
        result = RetrievalResult()
        assert result.content == ""
        assert result.references == []
        assert result.activity is None

    def test_with_references(self):
        result = RetrievalResult(
            content="Answer text",
            references=[{"source_data": {"source_file": "doc.pdf", "page_number": 1}}],
        )
        assert len(result.references) == 1
        assert result.references[0]["source_data"]["source_file"] == "doc.pdf"
