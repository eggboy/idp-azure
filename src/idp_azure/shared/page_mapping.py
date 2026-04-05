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

# Ordered from most-specific to least-specific so the first match wins.
_PAGE_MARKERS: list[re.Pattern[str]] = [
    # <!-- PageNumber="3" -->
    re.compile(r'<!--\s*PageNumber\s*=\s*"(\d+)"\s*-->'),
    # <!-- Page 3 -->
    re.compile(r"<!--\s*Page\s+(\d+)\s*-->"),
    # ### Image from Page 3
    re.compile(r"^###\s+Image\s+from\s+Page\s+(\d+)", re.MULTILINE),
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
