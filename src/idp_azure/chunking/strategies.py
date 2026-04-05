"""Per-format chunking strategy selection.

Different document types benefit from different chunk sizes, recipes,
and overlap settings.  This module encapsulates that knowledge so the
pipeline layer can remain generic.
"""

from __future__ import annotations

from pathlib import Path

from chonkie import Pipeline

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


def get_chunking_config(file_path: Path) -> dict:
    """Return optimal Chonkie configuration for a given file type."""
    suffix = file_path.suffix.lower()
    return _CONFIGS.get(suffix, _DEFAULT_CONFIG)


def create_pipeline_for_document(file_path: Path) -> Pipeline:
    """Create a Chonkie pipeline tailored to the document type."""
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

    # Add overlap for context continuity
    if config["overlap"] > 0:
        pipe = pipe.refine_with("overlap", context_size=config["overlap"])

    return pipe
