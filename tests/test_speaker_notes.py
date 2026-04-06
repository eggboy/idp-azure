"""Tests for speaker notes extraction from .pptx files."""

from __future__ import annotations

from pptx import Presentation
from pptx.util import Inches

from idp_azure.ingestion.speaker_notes import extract_speaker_notes


def _create_pptx_with_notes(slides, path):
    """Create a .pptx file with given slides and optional speaker notes.

    Each entry is ``(slide_title, notes_text_or_None)``.
    """
    prs = Presentation()
    blank_layout = prs.slide_layouts[6]  # blank layout

    for title, notes in slides:
        slide = prs.slides.add_slide(blank_layout)
        tx_box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(5), Inches(1))
        tx_box.text_frame.text = title

        if notes:
            slide.notes_slide.notes_text_frame.text = notes

    prs.save(str(path))
    return path


class TestExtractSpeakerNotes:
    """Tests for extract_speaker_notes."""

    def test_extracts_notes_from_slides(self, tmp_path):
        pptx_path = _create_pptx_with_notes(
            [
                ("Slide 1", "These are notes for slide 1"),
                ("Slide 2", "Notes for slide 2 with details"),
                ("Slide 3", None),  # no notes
            ],
            tmp_path / "test.pptx",
        )
        notes = extract_speaker_notes(pptx_path)
        assert len(notes) == 2
        assert "### Notes from Page 1" in notes[0]
        assert "notes for slide 1" in notes[0]
        assert "### Notes from Page 2" in notes[1]
        assert "Notes for slide 2" in notes[1]

    def test_no_notes_returns_empty(self, tmp_path):
        pptx_path = _create_pptx_with_notes(
            [("Slide 1", None), ("Slide 2", None)],
            tmp_path / "test.pptx",
        )
        notes = extract_speaker_notes(pptx_path)
        assert notes == []

    def test_non_pptx_file_returns_empty(self, tmp_path):
        pdf_path = tmp_path / "test.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 fake")
        notes = extract_speaker_notes(pdf_path)
        assert notes == []

    def test_empty_notes_skipped(self, tmp_path):
        pptx_path = _create_pptx_with_notes(
            [
                ("Slide 1", "Real notes here"),
                ("Slide 2", "   "),  # whitespace-only
            ],
            tmp_path / "test.pptx",
        )
        notes = extract_speaker_notes(pptx_path)
        assert len(notes) == 1
        assert "Page 1" in notes[0]

    def test_page_numbers_match_slide_order(self, tmp_path):
        pptx_path = _create_pptx_with_notes(
            [
                ("Slide 1", None),
                ("Slide 2", None),
                ("Slide 3", "Notes on slide 3"),
                ("Slide 4", None),
                ("Slide 5", "Notes on slide 5"),
            ],
            tmp_path / "test.pptx",
        )
        notes = extract_speaker_notes(pptx_path)
        assert len(notes) == 2
        assert "Page 3" in notes[0]
        assert "Page 5" in notes[1]
