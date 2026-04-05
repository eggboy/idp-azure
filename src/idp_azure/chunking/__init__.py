"""Chunking bounded context — document splitting with Chonkie."""

from idp_azure.chunking.pipeline import chunk_document, create_chunking_pipeline
from idp_azure.chunking.strategies import create_pipeline_for_document, get_chunking_config

__all__ = [
    "chunk_document",
    "create_chunking_pipeline",
    "create_pipeline_for_document",
    "get_chunking_config",
]
