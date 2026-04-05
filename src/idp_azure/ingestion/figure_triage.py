"""Figure triage using CU metadata.

Decides how to handle each figure detected by Azure Content Understanding:

* ``CHART`` / ``MERMAID`` figures already carry structured content
  (Chart.js or Mermaid syntax) and a description from CU — no Vision
  call needed.
* ``UNKNOWN`` figures may be diagrams, photos, or complex visuals.
  If CU provides a useful description, it is used directly.  Otherwise,
  the figure region is cropped from the PDF page and sent to Vision.

This replaces the crude ``width > 400 and height > 400`` pixel check
in ``hybrid_extract`` with content-aware classification powered by
Azure Content Understanding.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from azure.ai.contentunderstanding.models import DocumentContent

logger = logging.getLogger(__name__)

# Minimum description length to consider "useful" from CU
_MIN_DESCRIPTION_LENGTH = 20


class FigureAction(StrEnum):
    """What to do with a detected figure."""

    USE_CU_CONTENT = "use_cu_content"
    SEND_TO_VISION = "send_to_vision"
    SKIP = "skip"


@dataclass(frozen=True)
class FigureInfo:
    """Resolved information about a single figure."""

    action: FigureAction
    page_number: int
    description: str
    content: str
    source: str  # bounding polygon, e.g. "D(1,x1,y1,...)"


def _parse_page_from_source(source: str) -> int:
    """Extract page number from a CU source polygon string.

    Format: ``D(pageNumber, x1, y1, ...)`` — page numbers are 1-indexed.
    """
    if not source:
        return 0
    m = re.match(r"D\((\d+)", source)
    return int(m.group(1)) if m else 0


def _parse_bbox_from_source(source: str) -> tuple[float, float, float, float] | None:
    """Extract bounding box (x_min, y_min, x_max, y_max) from a CU source polygon.

    Supports both polygon ``D(page,x1,y1,x2,y2,x3,y3,x4,y4)``
    and axis-aligned ``D(page,left,top,width,height)`` formats.
    """
    if not source:
        return None
    m = re.match(r"D\((\d+),(.+)\)", source)
    if not m:
        return None
    coords = [float(c) for c in m.group(2).split(",")]
    if len(coords) == 4:
        # Axis-aligned: left, top, width, height
        left, top, width, height = coords
        return (left, top, left + width, top + height)
    if len(coords) == 8:
        # Polygon: x1,y1,x2,y2,x3,y3,x4,y4
        xs = coords[0::2]
        ys = coords[1::2]
        return (min(xs), min(ys), max(xs), max(ys))
    return None


def triage_figures(
    document_content: DocumentContent | None,
) -> list[FigureInfo]:
    """Classify each CU figure and decide how to handle it.

    Returns a list of :class:`FigureInfo` with the recommended action
    for each figure.
    """
    if document_content is None:
        return []

    figures = document_content.get("figures") or []
    if not figures:
        return []

    results: list[FigureInfo] = []
    for fig in figures:
        kind = (fig.get("kind") or "unknown").lower()
        description = (fig.get("description") or "").strip()
        # content may be a string (mermaid) or dict (chart.js)
        raw_content = fig.get("content")
        content = str(raw_content) if raw_content else ""
        source = fig.get("source") or ""
        page = _parse_page_from_source(source)

        if kind in ("chart", "mermaid"):
            # CU already extracted structured content — use it directly
            action = FigureAction.USE_CU_CONTENT
            logger.debug("Figure on page %d: kind=%s → using CU content", page, kind)
        elif description and len(description) >= _MIN_DESCRIPTION_LENGTH:
            # CU provided a meaningful description — use it
            action = FigureAction.USE_CU_CONTENT
            logger.debug(
                "Figure on page %d: kind=%s, has description → using CU content",
                page,
                kind,
            )
        else:
            # Unknown figure without useful description — needs Vision
            action = FigureAction.SEND_TO_VISION
            logger.debug(
                "Figure on page %d: kind=%s, no description → send to Vision",
                page,
                kind,
            )

        results.append(
            FigureInfo(
                action=action,
                page_number=page,
                description=description,
                content=content,
                source=source,
            )
        )

    return results


def build_figure_descriptions(
    figure_infos: list[FigureInfo],
) -> list[str]:
    """Build markdown descriptions from figures that use CU content.

    Returns descriptions only for figures with ``USE_CU_CONTENT`` action.
    Figures needing Vision are excluded (they'll be handled separately).
    """
    descriptions: list[str] = []
    for fig in figure_infos:
        if fig.action != FigureAction.USE_CU_CONTENT:
            continue

        parts: list[str] = [f"### Figure from Page {fig.page_number}"]

        if fig.description:
            parts.append(fig.description)

        if fig.content:
            parts.append(f"\n```\n{fig.content}\n```")

        descriptions.append("\n\n".join(parts))

    return descriptions
