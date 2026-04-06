"""Extract speaker notes from PowerPoint (.pptx) files.

Speaker notes are not extracted by Azure Content Understanding or
Document Intelligence — they live in a separate XML part inside the
.pptx zip structure.  This module uses ``python-pptx`` to read them
locally (no Azure API calls needed).

Notes are returned as page-keyed strings formatted for interleaving
into the CU markdown via :func:`~idp_azure.shared.content_assembly.interleave_image_descriptions`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)


def extract_speaker_notes(file_path: Path) -> list[str]:
    """Extract speaker notes from a .pptx file.

    Returns a list of markdown-formatted note strings, one per slide
    that has notes.  Each string includes a ``### Notes from Page N``
    heading so the content assembly module can place it at the correct
    page position.

    Returns an empty list for non-.pptx files or files without notes.
    """
    if file_path.suffix.lower() != ".pptx":
        return []

    try:
        from pptx import Presentation
    except ImportError:
        logger.warning("python-pptx not installed; skipping speaker notes extraction")
        return []

    try:
        prs = Presentation(str(file_path))
    except Exception:
        logger.warning("Failed to open %s with python-pptx; skipping notes", file_path.name, exc_info=True)
        return []

    notes: list[str] = []
    for i, slide in enumerate(prs.slides, 1):
        if not slide.has_notes_slide:
            continue

        text = slide.notes_slide.notes_text_frame.text.strip()
        if not text:
            continue

        notes.append(f"### Notes from Page {i}\n\n{text}")

    if notes:
        logger.info("Extracted speaker notes from %d slides in %s", len(notes), file_path.name)

    return notes
