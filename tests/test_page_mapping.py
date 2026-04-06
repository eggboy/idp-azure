"""Tests for page mapping — build_page_map_from_pages content matching."""

from __future__ import annotations

from idp_azure.shared.page_mapping import build_page_map_from_pages, get_page_number


def _make_document_content(
    pages: list[dict],
    paragraphs: list[dict],
) -> dict:
    """Build a minimal DocumentContent-like dict for testing."""
    return {"pages": pages, "paragraphs": paragraphs}


def _make_page(page_number: int, offset: int, length: int) -> dict:
    return {
        "page_number": page_number,
        "spans": [{"offset": offset, "length": length}],
    }


def _make_para(
    content: str,
    offset: int,
    role: str | None = None,
) -> dict:
    para: dict = {
        "content": content,
        "span": {"offset": offset, "length": len(content)},
    }
    if role:
        para["role"] = role
    return para


class TestBuildPageMapFromPages:
    def test_basic_two_pages(self):
        text = (
            "This is the first page with enough content to match reliably. "
            "Second page starts here with different content for matching."
        )
        dc = _make_document_content(
            pages=[
                _make_page(1, 0, 63),
                _make_page(2, 63, 60),
            ],
            paragraphs=[
                _make_para("This is the first page with enough content to match reliably.", 0),
                _make_para("Second page starts here with different content for matching.", 63),
            ],
        )
        page_map = build_page_map_from_pages(text, dc)
        assert page_map is not None
        assert get_page_number(page_map, 0) == 1
        assert get_page_number(page_map, 63) == 2

    def test_three_pages_after_noise_removal(self):
        """Page map works even when noise has been stripped from the text."""
        # Simulate: original markdown had headers removed, but paragraph
        # content remains in the denoised text.
        text = (
            "Introduction paragraph with substantial content here. "
            "Chapter two begins with new topics and analysis. "
            "Final conclusions are presented in the last section."
        )
        dc = _make_document_content(
            pages=[
                _make_page(1, 0, 100),
                _make_page(2, 100, 100),
                _make_page(3, 200, 100),
            ],
            paragraphs=[
                _make_para("HEADER", 0, role="pageHeader"),
                _make_para("Introduction paragraph with substantial content here.", 10),
                _make_para("HEADER", 100, role="pageHeader"),
                _make_para("Chapter two begins with new topics and analysis.", 120),
                _make_para("HEADER", 200, role="pageHeader"),
                _make_para("Final conclusions are presented in the last section.", 220),
            ],
        )
        page_map = build_page_map_from_pages(text, dc)
        assert page_map is not None

        idx1 = text.index("Introduction")
        idx2 = text.index("Chapter two")
        idx3 = text.index("Final conclusions")

        assert get_page_number(page_map, idx1) == 1
        assert get_page_number(page_map, idx2) == 2
        assert get_page_number(page_map, idx3) == 3

    def test_returns_none_when_no_pages(self):
        dc = _make_document_content(pages=[], paragraphs=[])
        assert build_page_map_from_pages("some text", dc) is None

    def test_returns_none_when_no_paragraphs(self):
        dc = _make_document_content(
            pages=[_make_page(1, 0, 100)],
            paragraphs=[],
        )
        assert build_page_map_from_pages("some text", dc) is None

    def test_skips_noise_paragraphs(self):
        text = "Real content paragraph on page one with sufficient length."
        dc = _make_document_content(
            pages=[_make_page(1, 0, 200)],
            paragraphs=[
                _make_para("Page 1", 0, role="pageHeader"),
                _make_para("Real content paragraph on page one with sufficient length.", 10),
            ],
        )
        page_map = build_page_map_from_pages(text, dc)
        assert page_map is not None
        assert get_page_number(page_map, 0) == 1

    def test_returns_none_when_all_paragraphs_are_noise(self):
        dc = _make_document_content(
            pages=[_make_page(1, 0, 100)],
            paragraphs=[
                _make_para("Page 1", 0, role="pageHeader"),
                _make_para("Footer", 80, role="pageFooter"),
            ],
        )
        assert build_page_map_from_pages("Page 1\nFooter", dc) is None

    def test_returns_none_when_snippets_too_short(self):
        dc = _make_document_content(
            pages=[_make_page(1, 0, 50), _make_page(2, 50, 50)],
            paragraphs=[
                _make_para("Short", 0),
                _make_para("Tiny", 50),
            ],
        )
        assert build_page_map_from_pages("Short\nTiny", dc) is None

    def test_works_with_interleaved_image_descriptions(self):
        """Content matching finds page text even after image interleaving."""
        text = (
            "First page content with a full paragraph of real information. "
            "\n\n### Figure from Page 1\n\nA chart showing revenue trends.\n\n"
            "Second page content with analysis and detailed discussion."
        )
        dc = _make_document_content(
            pages=[
                _make_page(1, 0, 100),
                _make_page(2, 100, 100),
            ],
            paragraphs=[
                _make_para("First page content with a full paragraph of real information.", 0),
                _make_para("Second page content with analysis and detailed discussion.", 100),
            ],
        )
        page_map = build_page_map_from_pages(text, dc)
        assert page_map is not None

        idx2 = text.index("Second page content")
        assert get_page_number(page_map, idx2) == 2
