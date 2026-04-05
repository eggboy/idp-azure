"""Tests for the ingestion router — file validation and routing logic."""

from __future__ import annotations

from pathlib import Path

import pytest

from idp_azure.domain.exceptions import EmptyFileError, FileTooLargeError, UnsupportedFileTypeError
from idp_azure.domain.models import AnalyzerChoice, FileType
from idp_azure.ingestion.router import SUPPORTED_EXTENSIONS, route_document, validate_file


class TestRouteDocument:
    """Tests for route_document()."""

    @pytest.mark.parametrize(
        ("filename", "expected"),
        [
            ("report.pdf", AnalyzerChoice.CONTENT_UNDERSTANDING),
            ("sheet.xlsx", AnalyzerChoice.CONTENT_UNDERSTANDING),
            ("photo.png", AnalyzerChoice.CONTENT_UNDERSTANDING),
            ("notes.txt", AnalyzerChoice.DIRECT_READ),
            ("readme.md", AnalyzerChoice.DIRECT_READ),
        ],
    )
    def test_known_extensions(self, filename: str, expected: AnalyzerChoice):
        assert route_document(Path(filename)) == expected

    def test_unsupported_extension(self):
        with pytest.raises(UnsupportedFileTypeError):
            route_document(Path("data.xyz"))


class TestValidateFile:
    """Tests for validate_file()."""

    def test_valid_pdf(self, tmp_file: Path):
        meta = validate_file(tmp_file)

        assert meta.file_name == "test.pdf"
        assert meta.file_type == FileType.PDF
        assert meta.analyzer == AnalyzerChoice.CONTENT_UNDERSTANDING
        assert meta.file_size_bytes > 0

    def test_valid_text(self, tmp_txt_file: Path):
        meta = validate_file(tmp_txt_file)

        assert meta.file_type == FileType.TEXT
        assert meta.analyzer == AnalyzerChoice.DIRECT_READ

    def test_empty_file(self, empty_file: Path):
        with pytest.raises(EmptyFileError):
            validate_file(empty_file)

    def test_file_not_found(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            validate_file(tmp_path / "nonexistent.pdf")

    def test_unsupported_type(self, tmp_path: Path):
        f = tmp_path / "data.xyz"
        f.write_text("content")
        with pytest.raises(UnsupportedFileTypeError):
            validate_file(f)

    def test_file_too_large(self, tmp_path: Path, monkeypatch):
        """Simulate a too-large file by lowering the max size."""
        import idp_azure.ingestion.router as router_mod

        monkeypatch.setattr(router_mod, "MAX_FILE_SIZE", 10)
        f = tmp_path / "big.pdf"
        f.write_bytes(b"x" * 100)
        with pytest.raises(FileTooLargeError):
            validate_file(f)


class TestSupportedExtensions:
    """Tests for the SUPPORTED_EXTENSIONS constant."""

    def test_contains_common_types(self):
        for ext in [".pdf", ".docx", ".xlsx", ".png", ".txt", ".md"]:
            assert ext in SUPPORTED_EXTENSIONS

    def test_no_dot_missing(self):
        for ext in SUPPORTED_EXTENSIONS:
            assert ext.startswith(".")
