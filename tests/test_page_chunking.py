"""Tests for unified page-first chunking pipeline."""

from __future__ import annotations

from idp_azure.chunking.pipeline import (
    _merge_continuous_pages,
    _should_merge_pages,
    _split_by_page_markers,
    chunk_document_by_page,
)


class TestSplitByPageMarkers:
    """Tests for _split_by_page_markers."""

    def test_no_markers(self):
        """Text without markers → single page 1 entry."""
        result = _split_by_page_markers("Hello world")
        assert result == [(1, "Hello world")]

    def test_page_break_markers(self):
        """PageBreak markers increment page numbers."""
        text = "Page one content\n<!-- PageBreak -->\nPage two content"
        result = _split_by_page_markers(text)
        assert len(result) == 2
        assert result[0] == (1, "Page one content")
        assert result[1] == (2, "Page two content")

    def test_explicit_page_number_markers(self):
        """PageNumber markers set explicit page numbers."""
        text = 'First page\n<!-- PageNumber="1" -->\nSecond page\n<!-- PageNumber="2" -->\nThird page'
        result = _split_by_page_markers(text)
        assert len(result) == 3
        assert result[0][0] == 1
        assert result[1][0] == 1  # explicit PageNumber="1" sets next to 1
        assert result[2][0] == 2

    def test_mixed_markers(self):
        """Mix of PageBreak and PageNumber markers."""
        text = 'Slide 1\n<!-- PageNumber="1" -->\nSlide 2\n<!-- PageBreak -->\nSlide 3'
        result = _split_by_page_markers(text)
        assert len(result) == 3
        assert result[0][0] == 1
        assert result[1][0] == 1
        assert result[2][0] == 2

    def test_empty_segments_skipped(self):
        """Empty segments between markers are skipped."""
        text = "Content\n<!-- PageBreak -->\n<!-- PageBreak -->\nMore content"
        result = _split_by_page_markers(text)
        assert len(result) == 2
        assert result[0][0] == 1
        assert result[1][0] == 3  # incremented twice

    def test_empty_text(self):
        result = _split_by_page_markers("")
        assert result == []

    def test_whitespace_only_segments_skipped(self):
        text = "   \n<!-- PageBreak -->\nActual content"
        result = _split_by_page_markers(text)
        assert len(result) == 1
        assert result[0][0] == 2


class TestChunkDocumentByPage:
    """Tests for chunk_document_by_page."""

    def test_basic_page_chunking(self):
        """Each page becomes one chunk."""
        text = (
            "# Slide 1\n\nFirst slide content here with enough text\n"
            "<!-- PageBreak -->\n"
            "# Slide 2\n\nSecond slide content here with enough text\n"
            "<!-- PageBreak -->\n"
            "# Slide 3\n\nThird slide content"
        )
        chunks = chunk_document_by_page(text, chunk_size=1024, source_file="test.pdf")
        assert len(chunks) == 3
        assert chunks[0].page_number == 1
        assert chunks[1].page_number == 2
        assert chunks[2].page_number == 3
        assert "Slide 1" in chunks[0].text
        assert "Slide 2" in chunks[1].text
        assert "Slide 3" in chunks[2].text

    def test_page_markers_stripped_from_chunks(self):
        """Page markers should not appear in chunk text."""
        text = '<!-- PageNumber="1" -->\nContent\n<!-- PageBreak -->\nMore'
        chunks = chunk_document_by_page(text, chunk_size=1024)
        for chunk in chunks:
            assert "PageBreak" not in chunk.text
            assert "PageNumber" not in chunk.text

    def test_chunk_ids_sequential(self):
        text = "A\n<!-- PageBreak -->\nB\n<!-- PageBreak -->\nC"
        chunks = chunk_document_by_page(text, chunk_size=1024)
        ids = [c.id for c in chunks]
        assert ids == ["chunk_0", "chunk_1", "chunk_2"]

    def test_source_file_and_type_propagated(self):
        text = "Page content"
        chunks = chunk_document_by_page(text, chunk_size=1024, source_file="deck.pdf", file_type="pdf")
        assert chunks[0].source_file == "deck.pdf"
        assert chunks[0].file_type == "pdf"

    def test_empty_text_returns_empty(self):
        chunks = chunk_document_by_page("", chunk_size=1024)
        assert chunks == []

    def test_whitespace_only_returns_empty(self):
        chunks = chunk_document_by_page("   \n\n  ", chunk_size=1024)
        assert chunks == []

    def test_oversized_page_is_split(self):
        """A page exceeding chunk_size should be split into sub-chunks."""
        # Create a page with ~200 words (tokens), set chunk_size very small
        long_page = " ".join(f"word{i}" for i in range(200))
        text = f"Short page content.\n<!-- PageBreak -->\n{long_page}"
        chunks = chunk_document_by_page(text, chunk_size=50)
        # The long page should be split into multiple chunks
        page2_chunks = [c for c in chunks if c.page_number == 2]
        assert len(page2_chunks) > 1
        # All sub-chunks should have page_number=2
        for c in page2_chunks:
            assert c.page_number == 2

    def test_single_page_no_markers(self):
        """Document with no page markers → single chunk."""
        text = "Just some content without any page markers."
        chunks = chunk_document_by_page(text, chunk_size=1024)
        assert len(chunks) == 1
        assert chunks[0].page_number == 1

    def test_explicit_page_numbers_preserved(self):
        """Explicit PageNumber markers should set correct page numbers."""
        text = '<!-- PageNumber="1" -->\nSlide 1\n<!-- PageNumber="2" -->\nSlide 2\n<!-- PageNumber="3" -->\nSlide 3'
        chunks = chunk_document_by_page(text, chunk_size=1024)
        pages = [c.page_number for c in chunks]
        assert pages == [1, 2, 3]

    def test_figure_descriptions_stay_with_page(self):
        """Interleaved figure descriptions should remain in the page chunk."""
        text = (
            "## Customer:\n\nAzure network team\n\n"
            "### Figure from Page 1\n\nDiagram showing architecture\n"
            "<!-- PageBreak -->\n"
            "## Challenge:\n\nScaling demands\n\n"
            "### Figure from Page 2\n\nChart with growth data"
        )
        chunks = chunk_document_by_page(text, chunk_size=1024)
        assert len(chunks) == 2
        assert "architecture" in chunks[0].text
        assert "growth data" in chunks[1].text


class TestShouldMergePages:
    """Tests for _should_merge_pages mid-sentence detection."""

    def test_mid_sentence_break(self):
        """Page ends without punctuation + next starts lowercase → merge."""
        assert _should_merge_pages(
            "The network operations team is responsible for",
            "managing the infrastructure across all regions.",
        )

    def test_clean_break_period(self):
        """Page ends with period → no merge."""
        assert not _should_merge_pages(
            "The team manages infrastructure.",
            "Another topic starts here.",
        )

    def test_clean_break_heading(self):
        """Next page starts with heading (uppercase) → no merge."""
        assert not _should_merge_pages(
            "End of previous section",
            "## New Section\n\nContent here.",
        )

    def test_clean_break_exclamation(self):
        assert not _should_merge_pages("Done!", "Next section starts.")

    def test_clean_break_question(self):
        assert not _should_merge_pages("What happened?", "The answer is clear.")

    def test_clean_break_colon(self):
        assert not _should_merge_pages("Key findings:", "First, the data shows.")

    def test_empty_prev_no_merge(self):
        assert not _should_merge_pages("", "some text")

    def test_empty_next_no_merge(self):
        assert not _should_merge_pages("some text", "")

    def test_next_starts_uppercase_no_merge(self):
        """Even without punctuation, uppercase start suggests new content."""
        assert not _should_merge_pages(
            "The team is responsible for",
            "Microsoft Azure provides cloud services.",
        )

    def test_bullet_list_no_merge(self):
        """Bullet list items start with special chars, not lowercase."""
        assert not _should_merge_pages(
            "The following items",
            "- First item\n- Second item",
        )


class TestMergeContinuousPages:
    """Tests for _merge_continuous_pages."""

    def test_no_merge_needed(self):
        """Pages with clean breaks stay separate."""
        pages = [
            (1, "First page content."),
            (2, "Second page content."),
            (3, "Third page content."),
        ]
        result = _merge_continuous_pages(pages)
        assert len(result) == 3

    def test_mid_sentence_pages_merged(self):
        """Adjacent pages with mid-sentence break are merged."""
        pages = [
            (1, "The team is responsible for"),
            (2, "managing the infrastructure."),
            (3, "New topic starts here."),
        ]
        result = _merge_continuous_pages(pages)
        assert len(result) == 2
        assert result[0][0] == 1  # keeps first page number
        assert "responsible for" in result[0][1]
        assert "managing the infrastructure" in result[0][1]
        assert result[1][0] == 3

    def test_chain_merge(self):
        """Multiple consecutive mid-sentence breaks merge into one block."""
        pages = [
            (1, "The network operations team"),
            (2, "is responsible for managing"),
            (3, "the infrastructure across regions."),
        ]
        result = _merge_continuous_pages(pages)
        assert len(result) == 1
        assert result[0][0] == 1
        assert "team" in result[0][1]
        assert "managing" in result[0][1]
        assert "regions" in result[0][1]

    def test_single_page(self):
        pages = [(1, "Only page.")]
        result = _merge_continuous_pages(pages)
        assert result == pages

    def test_empty_list(self):
        assert _merge_continuous_pages([]) == []

    def test_slide_pages_stay_separate(self):
        """Slide-like content (headings, complete sentences) → no merging."""
        pages = [
            (1, "## Customer:\n\nAzure network operations team."),
            (2, "## Challenge:\n\nNetwork demand increasing."),
            (3, "## Solution:\n\nAutomated workflows."),
        ]
        result = _merge_continuous_pages(pages)
        assert len(result) == 3


class TestChunkDocumentByPageWithMerge:
    """Integration tests: page splitting + merge + overflow."""

    def test_report_mid_sentence_merged(self):
        """Report-style: mid-sentence page break → pages merged into one chunk."""
        text = (
            "The team is responsible for\n"
            "<!-- PageBreak -->\n"
            "managing the cloud infrastructure.\n"
            "<!-- PageBreak -->\n"
            "## New Section\n\nDifferent topic here."
        )
        chunks = chunk_document_by_page(text, chunk_size=1024)
        assert len(chunks) == 2
        # First two pages merged
        assert "responsible for" in chunks[0].text
        assert "managing" in chunks[0].text
        assert chunks[0].page_number == 1
        # Third page separate
        assert "New Section" in chunks[1].text
        assert chunks[1].page_number == 3

    def test_slides_no_merge(self):
        """Slide-like: self-contained pages → no merging."""
        text = (
            "## Title Slide\n\nCompany presentation.\n"
            "<!-- PageBreak -->\n"
            "## Agenda\n\nToday we will cover:\n"
            "<!-- PageBreak -->\n"
            "## Summary\n\nKey takeaways."
        )
        chunks = chunk_document_by_page(text, chunk_size=1024)
        assert len(chunks) == 3
