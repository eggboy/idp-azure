"""Per-format chunking strategy selection.

Different document types benefit from different chunk sizes, recipes,
and overlap settings.  This module encapsulates that knowledge so the
pipeline layer can remain generic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from chonkie import Pipeline

if TYPE_CHECKING:
    from pathlib import Path

# Default configs per file extension
_CONFIGS: dict[str, dict] = {
    # Structured documents → larger chunks, respect structure
    ".pdf": {"chunk_size": 512, "recipe": "markdown", "overlap": 64},
    ".docx": {"chunk_size": 512, "recipe": "markdown", "overlap": 64},
    ".pptx": {"chunk_size": 256, "recipe": "markdown", "overlap": 32},
    # Spreadsheets → smaller chunks (each row/table is a unit)
    ".xlsx": {"chunk_size": 256, "recipe": "markdown", "overlap": 32},
    ".csv": {"chunk_size": 256, "recipe": "markdown", "overlap": 32},
    # Text formats → standard recursive
    ".txt": {"chunk_size": 512, "recipe": "default", "overlap": 64},
    ".md": {"chunk_size": 512, "recipe": "markdown", "overlap": 64},
    ".html": {"chunk_size": 512, "recipe": "markdown", "overlap": 64},
    ".htm": {"chunk_size": 512, "recipe": "markdown", "overlap": 64},
    # Images → typically single chunk (vision output)
    ".png": {"chunk_size": 1024, "recipe": "default", "overlap": 0},
    ".jpg": {"chunk_size": 1024, "recipe": "default", "overlap": 0},
    ".jpeg": {"chunk_size": 1024, "recipe": "default", "overlap": 0},
    ".tiff": {"chunk_size": 1024, "recipe": "default", "overlap": 0},
    ".bmp": {"chunk_size": 1024, "recipe": "default", "overlap": 0},
}

_DEFAULT_CONFIG = {"chunk_size": 512, "recipe": "markdown", "overlap": 64}


@dataclass(frozen=True)
class ChunkingConfig:
    """Pipeline plus overlap/merge parameters returned by strategy selection."""

    pipeline: Pipeline
    overlap_size: int
    min_chunk_tokens: int


def get_chunking_config(file_path: Path) -> dict:
    """Return optimal Chonkie configuration for a given file type."""
    suffix = file_path.suffix.lower()
    return _CONFIGS.get(suffix, _DEFAULT_CONFIG)


def create_pipeline_for_document(file_path: Path) -> ChunkingConfig:
    """Create a Chonkie pipeline tailored to the document type.

    The returned :class:`ChunkingConfig` contains the chunking pipeline
    (without overlap) and the overlap/merge parameters.  Overlap is
    applied by :func:`~idp_azure.chunking.pipeline.chunk_document` after
    merging small chunks so that the ``OverlapRefinery`` never encounters
    chunks smaller than ``context_size``.
    """
    config = get_chunking_config(file_path)

    pipe = Pipeline().chunk_with(
        "recursive",
        chunk_size=config["chunk_size"],
        recipe=config["recipe"],
    )

    # Add semantic refinement for structured documents
    if config["recipe"] == "markdown":
        pipe = pipe.chunk_with(
            "semantic",
            chunk_size=config["chunk_size"],
            threshold=0.7,
        )

    # Overlap is NOT added to the pipeline — it is applied after
    # small-chunk merging in chunk_document().

    return ChunkingConfig(
        pipeline=pipe,
        overlap_size=config["overlap"],
        min_chunk_tokens=config["overlap"],
    )
