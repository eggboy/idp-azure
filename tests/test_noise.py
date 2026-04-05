"""Tests for chunking.noise \u2014 span-based noise removal."""

from __future__ import annotations

import pytest

from idp_azure.chunking.noise import (
    _merge_spans,
    _rebuild_without_spans,
    _remove_page_numbers_regex,
    remove_noise,
)

# ---------------------------------------------------------------------------
# _merge_spans
# ---------------------------------------------------------------------------


class TestMergeSpans:
    def test_empty(self):
        assert _merge_spans([]) == []

    def test_no_overlap(self):
        assert _merge_spans([(0, 5), (10, 15)]) == [(0, 5), (10, 15)]

    def test_overlapping(self):
        assert _merge_spans([(0, 10), (5, 15)]) == [(0, 15)]

    def test_adjacent(self):
        assert _merge_spans([(0, 5), (5, 10)]) == [(0, 10)]

    def test_nested(self):
        assert _merge_spans([(0, 20), (5, 10)]) == [(0, 20)]

    def test_unsorted_input(self):
        assert _merge_spans([(10, 20), (0, 5), (3, 12)]) == [(0, 20)]

    def test_multiple_groups(self):
        assert _merge_spans([(0, 3), (2, 5), (10, 12), (11, 15)]) == [
            (0, 5),
            (10, 15),
        ]


# ---------------------------------------------------------------------------
# _rebuild_without_spans
# ---------------------------------------------------------------------------


class TestRebuildWithoutSpans:
    def test_no_spans(self):
        assert _rebuild_without_spans("hello world", []) == "hello world"

    def test_remove_middle(self):
        result = _rebuild_without_spans("hello cruel world", [(5, 11)])
        assert result == "hello world"

    def test_remove_start(self):
        result = _rebuild_without_spans("HEADER\ncontent", [(0, 7)])
        assert result == "content"

    def test_remove_end(self):
        result = _rebuild_without_spans("content\nFOOTER", [(7, 14)])
        assert result == "content"

    def test_remove_multiple(self):
        text = "HEADER\nbody\nFOOTER"
        result = _rebuild_without_spans(text, [(0, 7), (11, 18)])
        assert result == "body"

    def test_overlapping_spans_merged(self):
        text = "aaa bbb ccc ddd"
        result = _rebuild_without_spans(text, [(4, 8), (6, 12)])
        assert result == "aaa ddd"

    def test_normalizes_blank_lines(self):
        text = "line1\n\n\n\n\nline2"
        result = _rebuild_without_spans(text, [])
        assert result == "line1\n\nline2"


# ---------------------------------------------------------------------------
# remove_noise — primary path (CU paragraph metadata)
# ---------------------------------------------------------------------------


class TestRemoveNoisePrimary:
    @staticmethod
    def _make_doc_content(paragraphs):
        """Create a minimal DocumentContent-like dict."""
        return {"paragraphs": paragraphs}

    def test_removes_page_header(self):
        md = "Company Inc.\n\nActual content here."
        doc = self._make_doc_content(
            [
                {"role": "pageHeader", "content": "Company Inc.", "span": {"offset": 0, "length": 12}},
            ]
        )
        result = remove_noise(md, doc)
        assert "Company Inc." not in result
        assert "Actual content here." in result

    def test_removes_page_footer(self):
        md = "Body text.\n\nConfidential"
        doc = self._make_doc_content(
            [
                {"role": "pageFooter", "content": "Confidential", "span": {"offset": 12, "length": 12}},
            ]
        )
        result = remove_noise(md, doc)
        assert "Confidential" not in result
        assert "Body text." in result

    def test_removes_page_number(self):
        md = "Content\n\nPage 5 of 10"
        doc = self._make_doc_content(
            [
                {"role": "pageNumber", "content": "Page 5 of 10", "span": {"offset": 9, "length": 12}},
            ]
        )
        result = remove_noise(md, doc)
        assert "Page 5 of 10" not in result
        assert "Content" in result

    def test_removes_multiple_noise_types(self):
        md = "HEADER\n\nBody paragraph.\n\nPage 1\n\nFOOTER"
        doc = self._make_doc_content(
            [
                {"role": "pageHeader", "content": "HEADER", "span": {"offset": 0, "length": 6}},
                {"role": "pageNumber", "content": "Page 1", "span": {"offset": 25, "length": 6}},
                {"role": "pageFooter", "content": "FOOTER", "span": {"offset": 33, "length": 6}},
            ]
        )
        result = remove_noise(md, doc)
        assert "Body paragraph." in result
        assert "HEADER" not in result
        assert "Page 1" not in result
        assert "FOOTER" not in result

    def test_preserves_title(self):
        md = "# Document Title\n\nBody text."
        doc = self._make_doc_content(
            [
                {"role": "title", "content": "Document Title", "span": {"offset": 2, "length": 14}},
            ]
        )
        result = remove_noise(md, doc)
        assert "Document Title" in result

    def test_preserves_section_heading(self):
        md = "## Section One\n\nContent."
        doc = self._make_doc_content(
            [
                {"role": "sectionHeading", "content": "Section One", "span": {"offset": 3, "length": 11}},
            ]
        )
        result = remove_noise(md, doc)
        assert "Section One" in result

    def test_no_paragraphs_returns_unchanged(self):
        md = "Some text."
        doc = self._make_doc_content([])
        assert remove_noise(md, doc) == "Some text."

    def test_no_noise_roles_returns_unchanged(self):
        md = "# Title\n\nBody."
        doc = self._make_doc_content(
            [
                {"role": "title", "content": "Title", "span": {"offset": 2, "length": 5}},
            ]
        )
        assert remove_noise(md, doc) == md

    def test_empty_markdown(self):
        assert remove_noise("", {"paragraphs": []}) == ""

    def test_paragraph_without_span_skipped(self):
        md = "Header\n\nBody."
        doc = self._make_doc_content(
            [
                {"role": "pageHeader", "content": "Header"},  # no span
            ]
        )
        result = remove_noise(md, doc)
        assert "Header" in result  # not removed since no span

    def test_preserves_page_markers(self):
        """Page markers used by page_mapping must survive noise removal."""
        md = '<!-- PageBreak -->\n\nHeader\n\nBody.\n\n<!-- PageNumber="2" -->'
        doc = self._make_doc_content(
            [
                {"role": "pageHeader", "content": "Header", "span": {"offset": 19, "length": 6}},
            ]
        )
        result = remove_noise(md, doc)
        assert "<!-- PageBreak -->" in result
        assert '<!-- PageNumber="2" -->' in result
        assert "Header" not in result
        assert "Body." in result


# ---------------------------------------------------------------------------
# remove_noise — fallback path (regex)
# ---------------------------------------------------------------------------


class TestRemoveNoiseFallback:
    def test_removes_page_x_of_y(self):
        md = "Content.\n\nPage 3 of 10\n\nMore content."
        result = remove_noise(md)
        assert "Page 3 of 10" not in result
        assert "Content." in result
        assert "More content." in result

    def test_removes_bare_number(self):
        md = "Content.\n\n42\n\nMore."
        result = remove_noise(md)
        assert "\n42\n" not in result

    def test_removes_dash_number(self):
        md = "Content.\n\n- 5 -\n\nMore."
        result = remove_noise(md)
        assert "- 5 -" not in result

    def test_removes_slash_format(self):
        md = "Content.\n\n3/10\n\nMore."
        result = remove_noise(md)
        assert "3/10" not in result

    def test_preserves_long_numbers(self):
        """Five+ digit numbers are likely not page numbers."""
        md = "Revenue was 12345.\n\n67890 units."
        result = remove_noise(md)
        assert "12345" in result
        assert "67890" in result

    def test_preserves_numbers_in_text(self):
        """Numbers within paragraphs should not be removed."""
        md = "The value is 42 and that matters."
        result = remove_noise(md)
        assert "42" in result

    def test_none_document_content_uses_fallback(self):
        md = "Content.\n\nPage 1 of 5\n\nMore."
        result = remove_noise(md, document_content=None)
        assert "Page 1 of 5" not in result


# ---------------------------------------------------------------------------
# _remove_page_numbers_regex (internal)
# ---------------------------------------------------------------------------


class TestPageNumberRegex:
    @pytest.mark.parametrize(
        "line",
        [
            "Page 1",
            "Page 1 of 10",
            "Page 123 of 456",
            "- 5 -",
            "\u2013 3 \u2013",
            "\u2014 7 \u2014",
            "3/10",
            "1",
            "42",
            "999",
        ],
    )
    def test_removes_standalone_page_numbers(self, line):
        md = f"Body.\n\n{line}\n\nMore."
        result = _remove_page_numbers_regex(md)
        assert line.strip() not in result

    @pytest.mark.parametrize(
        "text",
        [
            "This is page 5 of the report.",
            "We had 42 participants.",
            "Error code 12345 occurred.",
        ],
    )
    def test_preserves_inline_numbers(self, text):
        result = _remove_page_numbers_regex(text)
        assert result == text
