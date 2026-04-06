"""Page-number mapping for chunked documents.

Extracts page-break markers inserted by Azure Content Understanding,
Azure Document Intelligence, and the vision extractor, then maps
character offsets to page numbers so each chunk can carry accurate
page metadata.

Supported marker formats
------------------------
- ``<!-- PageBreak -->``       — Azure CU / DI page separator
- ``<!-- PageNumber="N" -->``  — Azure CU explicit page number
- ``<!-- Page N -->``          — vision extractor per-page header
- ``### Image from Page N``   — hybrid-extract image descriptions
"""

from __future__ import annotations

import re
from bisect import bisect_right
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from azure.ai.contentunderstanding.models import DocumentContent

# Ordered from most-specific to least-specific so the first match wins.
_PAGE_MARKERS: list[re.Pattern[str]] = [
    # <!-- PageNumber="3" -->
    re.compile(r'<!--\s*PageNumber\s*=\s*"(\d+)"\s*-->'),
    # <!-- Page 3 -->
    re.compile(r"<!--\s*Page\s+(\d+)\s*-->"),
    # ### Image from Page 3 / ### Figure from Page 3
    re.compile(r"^###\s+(?:Image|Figure)\s+from\s+Page\s+(\d+)", re.MULTILINE),
]

# Matches any marker (with or without a page number) so we can strip them.
_STRIP_RE = re.compile(
    r"<!--\s*PageBreak\s*-->"
    r"|<!--\s*PageNumber\s*=\s*\"\d+\"\s*-->"
    r"|<!--\s*Page\s+\d+\s*-->"
)


def build_page_map(text: str) -> list[tuple[int, int]]:
    """Return a sorted list of ``(char_offset, page_number)`` entries.

    The first entry is always ``(0, 1)`` so that text before any marker
    is assigned to page 1.

    For ``<!-- PageBreak -->`` (no explicit number) the page counter is
    incremented from the last known page.
    """
    entries: list[tuple[int, int]] = [(0, 1)]
    current_page = 1

    # Find explicit page-number markers
    for pattern in _PAGE_MARKERS:
        for m in pattern.finditer(text):
            page = int(m.group(1))
            entries.append((m.start(), page))
            current_page = max(current_page, page)

    # Find PageBreak markers (no explicit number → auto-increment)
    for m in re.finditer(r"<!--\s*PageBreak\s*-->", text):
        # Only auto-number if there's no explicit marker at this position
        if not any(offset == m.start() for offset, _ in entries if offset == m.start()):
            current_page += 1
            entries.append((m.start(), current_page))

    entries.sort(key=lambda e: e[0])

    # Deduplicate — keep highest page number at each offset
    deduped: list[tuple[int, int]] = []
    for offset, page in entries:
        if deduped and deduped[-1][0] == offset:
            deduped[-1] = (offset, max(deduped[-1][1], page))
        else:
            deduped.append((offset, page))

    return deduped


def get_page_number(page_map: list[tuple[int, int]], offset: int) -> int:
    """Look up the page number for a character *offset*.

    Uses binary search over the page map built by :func:`build_page_map`.
    Returns 1 when the page map is empty.
    """
    if not page_map:
        return 1
    offsets = [o for o, _ in page_map]
    idx = bisect_right(offsets, offset) - 1
    return page_map[max(idx, 0)][1]


def strip_page_markers(text: str) -> str:
    """Remove all page-break / page-number markers from *text*."""
    return _STRIP_RE.sub("", text)


# Roles that identify noise paragraphs (headers, footers, page numbers).
_NOISE_ROLES = frozenset({"pageHeader", "pageFooter", "pageNumber"})

# Minimum snippet length for reliable content matching.
_MIN_SNIPPET_LEN = 20


def build_page_map_from_pages(
    text: str,
    document_content: DocumentContent,
) -> list[tuple[int, int]] | None:
    """Build a page map from CU ``pages`` + ``paragraphs`` metadata.

    Uses **content matching** to locate each page's first non-noise
    paragraph in *text* (the fully processed document content).  This is
    resilient to noise removal and image-description interleaving
    because it matches by text content, not by original byte offsets.

    Returns ``None`` when insufficient metadata is available so the
    caller can fall back to inline-marker parsing.
    """
    pages = document_content.get("pages") or []
    paragraphs = document_content.get("paragraphs") or []
    if not pages or not paragraphs:
        return None

    # Build sorted list of (original_offset, paragraph) for non-noise paragraphs.
    para_entries = []
    for para in paragraphs:
        role = para.get("role")
        if role and role in _NOISE_ROLES:
            continue
        span = para.get("span")
        if span:
            para_entries.append((span["offset"], para))
    para_entries.sort(key=lambda x: x[0])

    # Build page span lookup: (span_start, span_end, page_number)
    page_spans: list[tuple[int, int, int]] = []
    for page in pages:
        pn = page.get("page_number") or page.get("pageNumber") or 0
        for span in page.get("spans") or []:
            page_spans.append((span["offset"], span["offset"] + span["length"], pn))
    page_spans.sort()

    # For each page, find the first non-noise paragraph and extract a
    # matching snippet.
    page_snippets: dict[int, str] = {}
    for para_offset, para in para_entries:
        # Determine which page this paragraph belongs to.
        pn = 0
        for ps_start, ps_end, ps_pn in page_spans:
            if ps_start <= para_offset < ps_end:
                pn = ps_pn
                break
        if pn == 0 or pn in page_snippets:
            continue
        content = (para.get("content") or "").strip()
        if len(content) >= _MIN_SNIPPET_LEN:
            page_snippets[pn] = content[:100]

    if not page_snippets:
        return None

    # Locate snippets in the final text via substring search.
    entries: list[tuple[int, int]] = [(0, 1)]
    for pn in sorted(page_snippets):
        if pn <= 1:
            continue
        snippet = page_snippets[pn]
        idx = text.find(snippet)
        if idx >= 0:
            entries.append((idx, pn))

    entries.sort(key=lambda e: e[0])
    return entries
