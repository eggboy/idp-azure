"""Embedding generation using Azure OpenAI.

Embeddings are generated in batches (max 16 texts per call) and
used to populate the ``content_vector`` field in the search index.
"""

from __future__ import annotations

import logging

from openai import AzureOpenAI

from idp_azure.shared.resilience import retry_on_transient

logger = logging.getLogger(__name__)

EMBEDDING_BATCH_SIZE = 16


@retry_on_transient()
def create_embeddings(
    client: AzureOpenAI,
    texts: list[str],
    deployment: str = "text-embedding-3-large",
) -> list[list[float]]:
    """Generate embeddings for a batch of texts."""
    response = client.embeddings.create(model=deployment, input=texts)
    return [item.embedding for item in response.data]


def create_embeddings_batched(
    client: AzureOpenAI,
    texts: list[str],
    deployment: str = "text-embedding-3-large",
    batch_size: int = EMBEDDING_BATCH_SIZE,
) -> list[list[float]]:
    """Generate embeddings in batches to respect API rate limits."""
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        embeddings = create_embeddings(client, batch, deployment)
        all_embeddings.extend(embeddings)
        logger.debug("Embedded batch %d–%d of %d texts", i, i + len(batch), len(texts))
    return all_embeddings
