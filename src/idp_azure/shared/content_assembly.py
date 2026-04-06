"""Document content assembly — interleave image descriptions at page positions.

Instead of appending all image descriptions as a blob at the end of the
document, this module inserts each description inline near its source
page.  This preserves spatial context so the chunker keeps image
descriptions close to their surrounding text.
"""

from __future__ import annotations

import re

_DESC_PAGE_RE = re.compile(r"###\s+(?:Image|Figure|Notes)\s+from\s+Page\s+(\d+)")

_PAGE_BREAK_RE = re.compile(r"(<!--\s*PageBreak\s*-->|<!--\s*PageNumber\s*=\s*\"\d+\"\s*-->)")

_PAGE_NUM_RE = re.compile(r'PageNumber\s*=\s*"(\d+)"')


def interleave_image_descriptions(
    markdown: str,
    image_descriptions: list[str],
) -> str:
    """Insert image descriptions at their page positions in *markdown*.

    Each description is expected to contain a heading like
    ``### Image from Page N`` or ``### Figure from Page N``.  The page
    number is extracted and the description is placed at the end of the
    corresponding page's content (just before the next page-break
    marker).

    Descriptions without a parseable page number, or whose page is not
    found in the markdown, are appended at the end.
    """
    if not image_descriptions:
        return markdown

    # Group descriptions by page number
    page_descs: dict[int, list[str]] = {}
    unmatched: list[str] = []
    for desc in image_descriptions:
        m = _DESC_PAGE_RE.search(desc)
        if m:
            page_descs.setdefault(int(m.group(1)), []).append(desc)
        else:
            unmatched.append(desc)

    if not page_descs and not unmatched:
        return markdown

    # Split markdown at page-break markers, keeping markers in the list.
    # Result alternates: [text, marker, text, marker, …, text]
    parts = _PAGE_BREAK_RE.split(markdown)

    result: list[str] = []
    current_page = 1

    for i, part in enumerate(parts):
        if i % 2 == 0:
            # Text segment — belongs to current_page
            result.append(part)
            if current_page in page_descs:
                for desc in page_descs.pop(current_page):
                    result.append(f"\n\n{desc}")
        else:
            # Page-break marker — update page for the next text segment
            m = _PAGE_NUM_RE.search(part)
            if m:
                current_page = int(m.group(1))
            else:
                current_page += 1
            result.append(part)

    # Remaining descriptions (page not found in markers, or no markers at all)
    remaining = []
    for descs in page_descs.values():
        remaining.extend(descs)
    remaining.extend(unmatched)

    if remaining:
        for desc in remaining:
            result.append(f"\n\n{desc}")

    return "".join(result)
