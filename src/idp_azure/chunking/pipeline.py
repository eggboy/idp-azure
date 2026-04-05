"""Chunking pipeline using Chonkie.

Pipeline stages:
1. RecursiveChunker — splits by markdown structure (headings / lists / code)
2. SemanticChunker — refines by semantic similarity within each chunk
3. OverlapRefinery — adds context overlap between adjacent chunks

Note: Embeddings are NOT computed here — the indexing step uses Azure
OpenAI ``text-embedding-3-large`` (3072d) which must match the search
index configuration.
"""

from __future__ import annotations

import logging

from chonkie import Pipeline, RecursiveChunker

from idp_azure.domain.models import Chunk
from idp_azure.shared.page_mapping import (
    build_page_map,
    get_page_number,
    strip_page_markers,
)

logger = logging.getLogger(__name__)


def create_chunking_pipeline(
    chunk_size: int = 512,
    overlap_size: int = 64,
) -> Pipeline:
    """Create a Chonkie pipeline optimized for document processing."""
    return (
        Pipeline()
        .chunk_with("recursive", chunk_size=chunk_size, recipe="markdown")
        .chunk_with("semantic", chunk_size=chunk_size, threshold=0.7)
        .refine_with("overlap", context_size=overlap_size)
    )


def chunk_document(
    pipeline: Pipeline,
    markdown_text: str,
    source_file: str = "",
    file_type: str = "",
) -> list[Chunk]:
    """Chunk a markdown document and return structured ``Chunk`` objects.

    Page numbers are inferred from page-break markers embedded in the
    markdown by the extraction step and assigned to each chunk based on
    its start position.  Markers are stripped from the final chunk text.
    """
    page_map = build_page_map(markdown_text)

    doc = pipeline.run(texts=markdown_text)

    chunks: list[Chunk] = []
    for i, chunk in enumerate(doc.chunks):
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


async def chunk_documents_async(
    documents: list[str],
    chunk_size: int = 512,
) -> list:
    """Process multiple documents concurrently with Chonkie."""
    chunker = RecursiveChunker.from_recipe("markdown", chunk_size=chunk_size)
    return await chunker.achunk_batch(documents)
