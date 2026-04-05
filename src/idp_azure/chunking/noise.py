"""Noise filtering for extracted markdown content.

Removes headers, footers, and page numbers from CU-extracted markdown
using paragraph role metadata (primary) or regex patterns (fallback).

The primary path uses ``DocumentContent.paragraphs`` with roles
``PAGE_HEADER``, ``PAGE_FOOTER``, and ``PAGE_NUMBER`` — each carrying
a ``span`` (offset + length) into the markdown string.  Identified
noise spans are merged and the markdown is rebuilt from the remaining
(kept) ranges.

When paragraph metadata is unavailable (e.g. direct-read or DI path),
a narrow regex fallback removes only standalone page-number lines.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from azure.ai.contentunderstanding.models import DocumentContent

NOISE_ROLES = frozenset({"pageHeader", "pageFooter", "pageNumber"})

# Regex fallback: standalone page-number lines only (very conservative).
_PAGE_NUMBER_RE = re.compile(
    r"^[ \t]*"
    r"(?:"
    r"Page\s+\d+(?:\s+of\s+\d+)?"  # Page 3, Page 3 of 10
    r"|\d+\s*/\s*\d+"  # 3/10
    r"|[-\u2013\u2014]\s*\d+\s*[-\u2013\u2014]"  # - 3 -, en-dash, em-dash variants
    r"|\d{1,4}"  # bare page number (1-4 digits)
    r")"
    r"[ \t]*$",
    re.MULTILINE,
)


def _merge_spans(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent (offset, end) intervals."""
    if not spans:
        return []
    sorted_spans = sorted(spans)
    merged = [sorted_spans[0]]
    for start, end in sorted_spans[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _rebuild_without_spans(text: str, noise_spans: list[tuple[int, int]]) -> str:
    """Rebuild *text* excluding the merged *noise_spans*."""
    merged = _merge_spans(noise_spans)
    parts: list[str] = []
    cursor = 0
    for start, end in merged:
        if cursor < start:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    result = "".join(parts)
    # Normalize runs of 3+ newlines to double newline
    return re.sub(r"\n{3,}", "\n\n", result).strip()


def remove_noise(
    markdown: str,
    document_content: DocumentContent | None = None,
) -> str:
    """Remove header/footer/page-number noise from *markdown*.

    Args:
        markdown: The raw markdown string from extraction.
        document_content: Optional ``DocumentContent`` from CU.  When
            provided, paragraph roles and spans are used for precise
            removal.  When absent, falls back to regex patterns.

    Returns:
        Cleaned markdown with noise elements removed.
    """
    if not markdown:
        return markdown

    # Primary path: use CU paragraph metadata
    if document_content is not None:
        paragraphs = document_content.get("paragraphs") or []
        noise_spans: list[tuple[int, int]] = []
        for para in paragraphs:
            role = para.get("role")
            if role in NOISE_ROLES:
                span = para.get("span")
                if span:
                    offset = span["offset"]
                    length = span["length"]
                    noise_spans.append((offset, offset + length))
        if noise_spans:
            return _rebuild_without_spans(markdown, noise_spans)
        # If metadata is present but no noise paragraphs found, return as-is
        return markdown

    # Fallback path: regex for standalone page numbers only
    return _remove_page_numbers_regex(markdown)


def _remove_page_numbers_regex(markdown: str) -> str:
    """Remove standalone page-number lines via regex (conservative)."""
    cleaned = _PAGE_NUMBER_RE.sub("", markdown)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()
