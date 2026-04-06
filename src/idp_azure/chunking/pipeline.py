"""Chunking pipeline using Chonkie.

Pipeline stages (structural / report-like path):
1. RecursiveChunker — splits by markdown structure (headings / lists / code)
2. SemanticChunker — refines by semantic similarity within each chunk
3. Merge — merge sub-threshold chunks so overlap never exceeds chunk size
4. OverlapRefinery — adds context overlap between adjacent chunks

Page-based path (slide-like documents):
1. Split on page markers (``<!-- PageBreak -->``, ``<!-- PageNumber="N" -->``)
2. Each page becomes one chunk (if under *chunk_size*)
3. Oversized pages are split with ``RecursiveChunker(recipe="default")``

Note: Embeddings are NOT computed here — the indexing step uses Azure
OpenAI ``text-embedding-3-large`` (3072d) which must match the search
index configuration.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from chonkie import Pipeline, RecursiveChunker
from chonkie.refinery.overlap import OverlapRefinery
from chonkie.types.base import Chunk as ChonkieChunk

from idp_azure.domain.models import Chunk
from idp_azure.shared.page_mapping import (
    build_page_map,
    get_page_number,
    strip_page_markers,
)

if TYPE_CHECKING:
    from idp_azure.chunking.strategies import ChunkingConfig

logger = logging.getLogger(__name__)

# Matches page-break / page-number markers emitted by CU / DI.
_PAGE_SPLIT_RE = re.compile(r"(?:<!--\s*PageBreak\s*-->|<!--\s*PageNumber\s*=\s*\"\d+\"\s*-->)")
_PAGE_NUM_RE = re.compile(r'PageNumber\s*=\s*"(\d+)"')


def create_chunking_pipeline(
    chunk_size: int = 512,
    overlap_size: int = 64,
) -> Pipeline:
    """Create a Chonkie pipeline optimized for document processing.

    .. deprecated::
        Prefer :func:`~idp_azure.chunking.strategies.create_pipeline_for_document`
        which returns a :class:`ChunkingConfig` with overlap applied after
        small-chunk merging.
    """
    return (
        Pipeline()
        .chunk_with("recursive", chunk_size=chunk_size, recipe="markdown")
        .chunk_with("semantic", chunk_size=chunk_size, threshold=0.7)
        .refine_with("overlap", context_size=overlap_size)
    )


def _merge_small_chonkie_chunks(
    chunks: list[ChonkieChunk],
    min_token_count: int,
) -> list[ChonkieChunk]:
    """Merge Chonkie chunks below *min_token_count* with their neighbors.

    Small chunks are merged into the preceding chunk.  If the very first
    chunk is small it is merged into the following chunk instead.
    """
    if not chunks or min_token_count <= 0:
        return chunks

    merged: list[ChonkieChunk] = []
    for chunk in chunks:
        if merged and chunk.token_count < min_token_count:
            prev = merged[-1]
            merged[-1] = ChonkieChunk(
                text=f"{prev.text}\n\n{chunk.text}",
                start_index=prev.start_index,
                end_index=chunk.end_index,
                token_count=prev.token_count + chunk.token_count,
            )
        else:
            merged.append(chunk)

    # If the first chunk is still small, merge it forward
    if len(merged) >= 2 and merged[0].token_count < min_token_count:
        first, second = merged[0], merged[1]
        merged[0:2] = [
            ChonkieChunk(
                text=f"{first.text}\n\n{second.text}",
                start_index=first.start_index,
                end_index=second.end_index,
                token_count=first.token_count + second.token_count,
            )
        ]

    return merged


def chunk_document(
    config_or_pipeline: ChunkingConfig | Pipeline,
    markdown_text: str,
    source_file: str = "",
    file_type: str = "",
    page_map: list[tuple[int, int]] | None = None,
) -> list[Chunk]:
    """Chunk a markdown document and return structured ``Chunk`` objects.

    Accepts either a :class:`ChunkingConfig` (preferred) or a legacy
    ``Pipeline``.  When a ``ChunkingConfig`` is provided, small chunks
    are merged before overlap is applied so the ``OverlapRefinery`` never
    encounters chunks smaller than ``context_size``.

    If *page_map* is provided (e.g. built from CU ``pages`` metadata)
    it is used directly; otherwise page numbers are inferred from
    inline page-break markers in the text.
    """
    from idp_azure.chunking.strategies import ChunkingConfig

    if isinstance(config_or_pipeline, ChunkingConfig):
        pipeline = config_or_pipeline.pipeline
        overlap_size = config_or_pipeline.overlap_size
        min_chunk_tokens = config_or_pipeline.min_chunk_tokens
        logger.info(
            "Using ChunkingConfig: overlap_size=%d, min_chunk_tokens=%d",
            overlap_size,
            min_chunk_tokens,
        )
    else:
        pipeline = config_or_pipeline
        overlap_size = 0
        min_chunk_tokens = 0
        logger.warning("Using legacy Pipeline (no merge/overlap control)")

    if page_map is None:
        page_map = build_page_map(markdown_text)

    doc = pipeline.run(texts=markdown_text)
    raw_chunks: list[ChonkieChunk] = list(doc.chunks)

    # Log chunk size distribution before merge
    if raw_chunks:
        sizes = [c.token_count for c in raw_chunks]
        small = [s for s in sizes if s < min_chunk_tokens]
        logger.info(
            "Pre-merge: %d chunks, token range [%d-%d], %d below threshold (%d)",
            len(sizes),
            min(sizes),
            max(sizes),
            len(small),
            min_chunk_tokens,
        )
        if small:
            for i, c in enumerate(raw_chunks):
                if c.token_count < min_chunk_tokens:
                    logger.info(
                        "  Small chunk[%d]: %d tokens, text=%r",
                        i,
                        c.token_count,
                        c.text[:80],
                    )

    # Merge small chunks before overlap to avoid warnings
    if min_chunk_tokens > 0:
        before = len(raw_chunks)
        raw_chunks = _merge_small_chonkie_chunks(raw_chunks, min_chunk_tokens)
        if len(raw_chunks) < before:
            logger.info(
                "Merged %d small chunks (%d → %d)",
                before - len(raw_chunks),
                before,
                len(raw_chunks),
            )

    # Log post-merge sizes to verify no chunk < overlap_size
    if raw_chunks and overlap_size > 0:
        post_sizes = [c.token_count for c in raw_chunks]
        still_small = [s for s in post_sizes if s < overlap_size]
        logger.info(
            "Post-merge: %d chunks, token range [%d-%d], %d still below overlap_size (%d)",
            len(post_sizes),
            min(post_sizes),
            max(post_sizes),
            len(still_small),
            overlap_size,
        )

    # Apply overlap after merging
    if overlap_size > 0 and len(raw_chunks) > 1:
        logger.info("Applying OverlapRefinery with context_size=%d", overlap_size)
        refinery = OverlapRefinery(context_size=overlap_size)
        raw_chunks = refinery.refine(raw_chunks)

    chunks: list[Chunk] = []
    for i, chunk in enumerate(raw_chunks):
        offset = getattr(chunk, "start_index", None)
        page = get_page_number(page_map, offset) if offset is not None else 1

        chunks.append(
            Chunk(
                id=f"chunk_{i}",
                text=strip_page_markers(chunk.text),
                token_count=chunk.token_count,
                page_number=page,
                source_file=source_file,
                file_type=file_type,
            )
        )

    return chunks


def _split_by_page_markers(text: str) -> list[tuple[int, str]]:
    """Split *text* on page-break markers into ``(page_number, content)`` pairs.

    Returns one entry per page.  The first segment (before any marker) is
    assigned to page 1.  Subsequent pages are numbered from explicit
    ``PageNumber`` markers or auto-incremented from ``PageBreak`` markers.
    """
    parts = _PAGE_SPLIT_RE.split(text)
    markers = _PAGE_SPLIT_RE.findall(text)

    pages: list[tuple[int, str]] = []
    current_page = 1

    for i, part in enumerate(parts):
        content = part.strip()
        if content:
            pages.append((current_page, content))

        # Advance page number from the marker following this segment
        if i < len(markers):
            m = _PAGE_NUM_RE.search(markers[i])
            if m:
                current_page = int(m.group(1))
            else:
                current_page += 1

    return pages


def _estimate_tokens(text: str) -> int:
    """Cheap token estimate (~0.75 words per token for English)."""
    return len(text.split())


# Sentence-terminal punctuation — if a page ends without one of these,
# the page break likely cuts a paragraph mid-sentence.
_SENTENCE_TERMINALS = frozenset(".!?:")


def _should_merge_pages(prev_text: str, next_text: str) -> bool:
    """Check if a page break cuts a paragraph mid-sentence.

    Returns ``True`` when adjacent pages should be merged because the
    break falls inside a sentence or paragraph.  Uses two signals:

    1. Previous page ends without sentence-terminal punctuation
    2. Next page starts with a lowercase letter (continuation)

    Both must be true to trigger a merge — this avoids false positives
    from bullet lists, headings, or slide text boxes.
    """
    prev_stripped = prev_text.rstrip()
    next_stripped = next_text.lstrip()

    if not prev_stripped or not next_stripped:
        return False

    # Check if previous page ends mid-sentence
    last_char = prev_stripped[-1]
    ends_mid_sentence = last_char not in _SENTENCE_TERMINALS

    # Check if next page starts with lowercase (continuation signal)
    first_alpha = ""
    for ch in next_stripped:
        if ch.isalpha():
            first_alpha = ch
            break

    starts_lowercase = first_alpha.islower() if first_alpha else False

    return ends_mid_sentence and starts_lowercase


def _merge_continuous_pages(
    page_blocks: list[tuple[int, str]],
) -> list[tuple[int, str]]:
    """Merge adjacent page blocks when a page break cuts mid-sentence.

    Returns merged blocks where each entry is ``(start_page, combined_text)``.
    The ``start_page`` is the first page number of the merged group.
    """
    if len(page_blocks) <= 1:
        return page_blocks

    merged: list[tuple[int, str]] = [page_blocks[0]]

    for page_num, page_text in page_blocks[1:]:
        prev_page, prev_text = merged[-1]

        if _should_merge_pages(prev_text, page_text):
            # Merge: combine text, keep the start page number
            merged[-1] = (prev_page, f"{prev_text}\n\n{page_text}")
            logger.debug(
                "Merged page %d into page %d (mid-sentence break)",
                page_num,
                prev_page,
            )
        else:
            merged.append((page_num, page_text))

    if len(merged) < len(page_blocks):
        logger.info(
            "Mid-sentence merge: %d pages → %d blocks",
            len(page_blocks),
            len(merged),
        )

    return merged


def chunk_document_by_page(
    text: str,
    chunk_size: int = 1024,
    source_file: str = "",
    file_type: str = "",
) -> list[Chunk]:
    """Chunk a document using page markers as the primary split.

    Unified pipeline for all document types:

    1. Split *text* on ``<!-- PageBreak -->`` / ``<!-- PageNumber="N" -->``
    2. Merge adjacent pages when a page break cuts a paragraph mid-sentence
    3. Each block becomes one :class:`Chunk` if it fits within *chunk_size*
    4. Oversized blocks are split with ``RecursiveChunker`` (plain-text,
       not markdown recipe — avoids re-fragmenting on ``##`` text-box
       headings from CU)
    5. Each chunk carries the ``page_number`` of its starting page

    Returns a list of :class:`Chunk` objects.
    """
    page_blocks = _split_by_page_markers(text)

    if not page_blocks:
        logger.warning("No page content found; returning single chunk")
        cleaned = strip_page_markers(text).strip()
        if not cleaned:
            return []
        return [
            Chunk(
                id="chunk_0",
                text=cleaned,
                token_count=_estimate_tokens(cleaned),
                page_number=1,
                source_file=source_file,
                file_type=file_type,
            )
        ]

    logger.info(
        "Page-based chunking: %d pages, chunk_size=%d",
        len(page_blocks),
        chunk_size,
    )

    # Merge adjacent pages where a page break cuts mid-sentence
    merged_blocks = _merge_continuous_pages(page_blocks)

    chunks: list[Chunk] = []
    chunk_idx = 0

    # Lazy-init: only create the chunker if an oversized block is encountered
    overflow_chunker: RecursiveChunker | None = None

    for page_num, block_content in merged_blocks:
        cleaned = strip_page_markers(block_content).strip()
        if not cleaned:
            continue

        token_est = _estimate_tokens(cleaned)

        if token_est <= chunk_size:
            chunks.append(
                Chunk(
                    id=f"chunk_{chunk_idx}",
                    text=cleaned,
                    token_count=token_est,
                    page_number=page_num,
                    source_file=source_file,
                    file_type=file_type,
                )
            )
            chunk_idx += 1
        else:
            # Oversized block — split with plain-text recursive chunker
            logger.info(
                "Block starting at page %d exceeds chunk_size (~%d tokens), splitting",
                page_num,
                token_est,
            )
            if overflow_chunker is None:
                overflow_chunker = RecursiveChunker(
                    chunk_size=chunk_size,
                )

            sub_chunks = overflow_chunker.chunk(cleaned)
            for sc in sub_chunks:
                chunks.append(
                    Chunk(
                        id=f"chunk_{chunk_idx}",
                        text=strip_page_markers(sc.text),
                        token_count=sc.token_count,
                        page_number=page_num,
                        source_file=source_file,
                        file_type=file_type,
                    )
                )
                chunk_idx += 1

    logger.info(
        "Page-based chunking produced %d chunks from %d pages (%d after merge)",
        len(chunks),
        len(page_blocks),
        len(merged_blocks),
    )
    return chunks


async def chunk_documents_async(
    documents: list[str],
    chunk_size: int = 512,
) -> list:
    """Process multiple documents concurrently with Chonkie."""
    chunker = RecursiveChunker.from_recipe("markdown", chunk_size=chunk_size)
    return await chunker.achunk_batch(documents)
