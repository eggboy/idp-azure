"""Tests for ingestion.figure_triage \u2014 CU-based figure classification."""

from __future__ import annotations

from idp_azure.ingestion.figure_triage import (
    FigureAction,
    FigureInfo,
    _parse_bbox_from_source,
    _parse_page_from_source,
    build_figure_descriptions,
    triage_figures,
)

# ---------------------------------------------------------------------------
# Source parsing
# ---------------------------------------------------------------------------


class TestParsePageFromSource:
    def test_polygon_format(self):
        assert _parse_page_from_source("D(3,1.0,2.0,3.0,2.0,3.0,5.0,1.0,5.0)") == 3

    def test_bbox_format(self):
        assert _parse_page_from_source("D(1,0.5,0.5,4.0,6.0)") == 1

    def test_empty_string(self):
        assert _parse_page_from_source("") == 0

    def test_malformed(self):
        assert _parse_page_from_source("invalid") == 0


class TestParseBboxFromSource:
    def test_polygon_format(self):
        bbox = _parse_bbox_from_source("D(1,1.0,2.0,3.0,2.0,3.0,5.0,1.0,5.0)")
        assert bbox == (1.0, 2.0, 3.0, 5.0)

    def test_bbox_format(self):
        bbox = _parse_bbox_from_source("D(1,0.5,1.0,4.0,6.0)")
        assert bbox == (0.5, 1.0, 4.5, 7.0)

    def test_empty_string(self):
        assert _parse_bbox_from_source("") is None

    def test_malformed(self):
        assert _parse_bbox_from_source("invalid") is None

    def test_wrong_coord_count(self):
        assert _parse_bbox_from_source("D(1,1.0,2.0)") is None


# ---------------------------------------------------------------------------
# triage_figures
# ---------------------------------------------------------------------------


class TestTriageFigures:
    @staticmethod
    def _make_doc(figures):
        return {"figures": figures}

    def test_chart_uses_cu_content(self):
        doc = self._make_doc(
            [
                {
                    "kind": "chart",
                    "description": "Sales chart showing Q1-Q4 revenue",
                    "content": {"type": "bar", "data": {}},
                    "source": "D(1,1.0,2.0,5.0,2.0,5.0,6.0,1.0,6.0)",
                }
            ]
        )
        results = triage_figures(doc)
        assert len(results) == 1
        assert results[0].action == FigureAction.USE_CU_CONTENT
        assert results[0].page_number == 1

    def test_mermaid_uses_cu_content(self):
        doc = self._make_doc(
            [
                {
                    "kind": "mermaid",
                    "description": "Flow diagram",
                    "content": "graph TD\n  A-->B",
                    "source": "D(2,0.5,0.5,7.0,0.5,7.0,4.0,0.5,4.0)",
                }
            ]
        )
        results = triage_figures(doc)
        assert len(results) == 1
        assert results[0].action == FigureAction.USE_CU_CONTENT
        assert results[0].page_number == 2

    def test_unknown_with_description_uses_cu(self):
        doc = self._make_doc(
            [
                {
                    "kind": "unknown",
                    "description": "A photograph showing the company headquarters building from the front entrance.",
                    "content": None,
                    "source": "D(3,1.0,1.0,6.0,1.0,6.0,5.0,1.0,5.0)",
                }
            ]
        )
        results = triage_figures(doc)
        assert len(results) == 1
        assert results[0].action == FigureAction.USE_CU_CONTENT

    def test_unknown_without_description_sends_to_vision(self):
        doc = self._make_doc(
            [
                {
                    "kind": "unknown",
                    "description": "",
                    "content": None,
                    "source": "D(1,2.0,3.0,5.0,3.0,5.0,7.0,2.0,7.0)",
                }
            ]
        )
        results = triage_figures(doc)
        assert len(results) == 1
        assert results[0].action == FigureAction.SEND_TO_VISION

    def test_unknown_with_short_description_sends_to_vision(self):
        doc = self._make_doc(
            [
                {
                    "kind": "unknown",
                    "description": "An image",
                    "content": None,
                    "source": "D(1,1.0,1.0,2.0,2.0)",
                }
            ]
        )
        results = triage_figures(doc)
        assert len(results) == 1
        assert results[0].action == FigureAction.SEND_TO_VISION

    def test_no_figures_returns_empty(self):
        assert triage_figures(self._make_doc([])) == []

    def test_none_document_returns_empty(self):
        assert triage_figures(None) == []

    def test_mixed_figures(self):
        doc = self._make_doc(
            [
                {
                    "kind": "chart",
                    "description": "Revenue chart with quarterly data",
                    "content": {"type": "line"},
                    "source": "D(1,1.0,1.0,5.0,1.0,5.0,4.0,1.0,4.0)",
                },
                {
                    "kind": "unknown",
                    "description": "",
                    "content": None,
                    "source": "D(2,0.5,0.5,3.0,3.0)",
                },
                {
                    "kind": "mermaid",
                    "description": "Sequence diagram of the auth flow",
                    "content": "sequenceDiagram\n  A->>B: Hello",
                    "source": "D(3,1.0,1.0,7.0,1.0,7.0,5.0,1.0,5.0)",
                },
            ]
        )
        results = triage_figures(doc)
        assert len(results) == 3
        assert results[0].action == FigureAction.USE_CU_CONTENT
        assert results[1].action == FigureAction.SEND_TO_VISION
        assert results[2].action == FigureAction.USE_CU_CONTENT

    def test_missing_optional_fields(self):
        doc = self._make_doc([{"kind": "unknown"}])
        results = triage_figures(doc)
        assert len(results) == 1
        assert results[0].action == FigureAction.SEND_TO_VISION
        assert results[0].page_number == 0


# ---------------------------------------------------------------------------
# build_figure_descriptions
# ---------------------------------------------------------------------------


class TestBuildFigureDescriptions:
    def test_chart_with_description_and_content(self):
        infos = [FigureInfo(FigureAction.USE_CU_CONTENT, 1, "Revenue by quarter", '{"type": "bar"}', "D(1,1,1,5,5)")]
        descs = build_figure_descriptions(infos)
        assert len(descs) == 1
        assert "### Figure from Page 1" in descs[0]
        assert "Revenue by quarter" in descs[0]
        assert '{"type": "bar"}' in descs[0]

    def test_skips_vision_action(self):
        infos = [FigureInfo(FigureAction.SEND_TO_VISION, 2, "", "", "D(2,1,1,5,5)")]
        assert build_figure_descriptions(infos) == []

    def test_description_only(self):
        infos = [FigureInfo(FigureAction.USE_CU_CONTENT, 3, "A photograph of the company building", "", "D(3,1,1,5,5)")]
        descs = build_figure_descriptions(infos)
        assert len(descs) == 1
        assert "A photograph" in descs[0]
        assert "```" not in descs[0]

    def test_empty_list(self):
        assert build_figure_descriptions([]) == []
