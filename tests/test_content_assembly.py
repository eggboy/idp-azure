"""Tests for content assembly — interleaving image descriptions."""

from __future__ import annotations

from idp_azure.shared.content_assembly import interleave_image_descriptions


class TestInterleaveImageDescriptions:
    """Tests for interleave_image_descriptions."""

    def test_no_descriptions_returns_markdown_unchanged(self):
        md = "# Title\n\nSome content"
        assert interleave_image_descriptions(md, []) == md

    def test_single_page_no_markers(self):
        """With no page markers, descriptions for page 1 append after content."""
        md = "# Title\n\nContent here"
        descs = ["### Figure from Page 1\n\nA bar chart"]
        result = interleave_image_descriptions(md, descs)
        assert result.startswith("# Title\n\nContent here")
        assert "### Figure from Page 1" in result
        assert "A bar chart" in result

    def test_description_placed_at_correct_page(self):
        md = "Page 1 content\n\n<!-- PageBreak -->\n\nPage 2 content\n\n<!-- PageBreak -->\n\nPage 3 content"
        descs = ["### Figure from Page 2\n\nChart on page 2"]
        result = interleave_image_descriptions(md, descs)

        # Description should appear between page 2 content and the second PageBreak
        idx_desc = result.index("### Figure from Page 2")
        idx_p2_content = result.index("Page 2 content")
        idx_p3_content = result.index("Page 3 content")
        assert idx_p2_content < idx_desc < idx_p3_content

    def test_multiple_descriptions_same_page(self):
        md = "Page 1 content\n\n<!-- PageBreak -->\n\nPage 2 content"
        descs = [
            "### Figure from Page 1\n\nFirst chart",
            "### Image from Page 1\n\nSecond image",
        ]
        result = interleave_image_descriptions(md, descs)

        idx_p1 = result.index("Page 1 content")
        idx_break = result.index("<!-- PageBreak -->")
        idx_first = result.index("First chart")
        idx_second = result.index("Second image")

        assert idx_p1 < idx_first < idx_break
        assert idx_p1 < idx_second < idx_break

    def test_descriptions_across_multiple_pages(self):
        md = "Page 1 content\n\n<!-- PageBreak -->\n\nPage 2 content\n\n<!-- PageBreak -->\n\nPage 3 content"
        descs = [
            "### Figure from Page 1\n\nChart 1",
            "### Figure from Page 3\n\nChart 3",
        ]
        result = interleave_image_descriptions(md, descs)

        idx_chart1 = result.index("Chart 1")
        idx_chart3 = result.index("Chart 3")
        idx_p2 = result.index("Page 2 content")

        assert idx_chart1 < idx_p2
        assert idx_chart3 > idx_p2

    def test_explicit_page_number_markers(self):
        md = 'Page 1 content\n\n<!-- PageNumber="2" -->\n\nPage 2 content\n\n<!-- PageNumber="3" -->\n\nPage 3 content'
        descs = ["### Figure from Page 2\n\nChart"]
        result = interleave_image_descriptions(md, descs)

        idx_chart = result.index("Chart")
        idx_p2 = result.index("Page 2 content")
        idx_p3 = result.index("Page 3 content")
        assert idx_p2 < idx_chart < idx_p3

    def test_unmatched_page_appended_at_end(self):
        md = "Page 1 content\n\n<!-- PageBreak -->\n\nPage 2 content"
        descs = ["### Figure from Page 5\n\nOrphan chart"]
        result = interleave_image_descriptions(md, descs)

        assert result.endswith("Orphan chart")

    def test_description_without_page_number_appended_at_end(self):
        md = "Page 1 content\n\n<!-- PageBreak -->\n\nPage 2 content"
        descs = ["Some raw description without a heading"]
        result = interleave_image_descriptions(md, descs)

        assert result.endswith("Some raw description without a heading")

    def test_image_heading_variant(self):
        """Both '### Image from Page N' and '### Figure from Page N' work."""
        md = "Content\n\n<!-- PageBreak -->\n\nPage 2"
        descs = ["### Image from Page 1\n\nPhoto description"]
        result = interleave_image_descriptions(md, descs)

        idx_desc = result.index("Photo description")
        idx_break = result.index("<!-- PageBreak -->")
        assert idx_desc < idx_break

    def test_empty_markdown_with_descriptions(self):
        result = interleave_image_descriptions("", ["### Figure from Page 1\n\nChart"])
        assert "Chart" in result

    def test_preserves_page_break_markers(self):
        md = "A\n\n<!-- PageBreak -->\n\nB"
        descs = ["### Figure from Page 1\n\nX"]
        result = interleave_image_descriptions(md, descs)
        assert "<!-- PageBreak -->" in result
