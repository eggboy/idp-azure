"""Azure AI Search index creation with integrated vectorizer.

The index uses an *integrated vectorizer* so Azure AI Search handles
text-to-vector conversion automatically — no manual embedding calls
are needed at query time.  The vectorizer authenticates to Azure OpenAI
via the search service's system-assigned managed identity.
"""

from __future__ import annotations

import logging

from azure.identity import DefaultAzureCredential
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SemanticConfiguration,
    SemanticField,
    SemanticPrioritizedFields,
    SemanticSearch,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)

logger = logging.getLogger(__name__)


def create_search_index(
    endpoint: str,
    index_name: str,
    aoai_endpoint: str,
    aoai_embedding_deployment: str = "text-embedding-3-large",
    aoai_embedding_model: str = "text-embedding-3-large",
    embedding_dimensions: int = 3072,
) -> None:
    """Create an Azure AI Search index with integrated vectorizer and semantic config.

    The integrated vectorizer lets Azure AI Search call Azure OpenAI for
    text-to-vector conversion using the search service's system-assigned
    managed identity.  The identity must have ``Cognitive Services OpenAI
    User`` on the target Azure OpenAI / Foundry resource.
    """
    credential = DefaultAzureCredential()
    index_client = SearchIndexClient(endpoint=endpoint, credential=credential)

    fields = [
        SimpleField(
            name="id",
            type=SearchFieldDataType.String,
            key=True,
            filterable=True,
            sortable=True,
            facetable=True,
        ),
        SearchableField(name="content", type=SearchFieldDataType.String),
        SearchableField(name="original_content", type=SearchFieldDataType.String),
        SearchableField(
            name="source_file",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),
        SimpleField(
            name="file_type",
            type=SearchFieldDataType.String,
            filterable=True,
            facetable=True,
        ),
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32, sortable=True),
        SimpleField(
            name="page_number",
            type=SearchFieldDataType.Int32,
            filterable=True,
            sortable=True,
        ),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            stored=False,
            vector_search_dimensions=embedding_dimensions,
            vector_search_profile_name="hnsw-profile",
        ),
    ]

    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="hnsw-alg")],
        profiles=[
            VectorSearchProfile(
                name="hnsw-profile",
                algorithm_configuration_name="hnsw-alg",
                vectorizer_name="aoai-vectorizer",
            ),
        ],
        vectorizers=[
            AzureOpenAIVectorizer(
                vectorizer_name="aoai-vectorizer",
                parameters=AzureOpenAIVectorizerParameters(
                    resource_url=aoai_endpoint,
                    deployment_name=aoai_embedding_deployment,
                    model_name=aoai_embedding_model,
                ),
            ),
        ],
    )

    semantic_config = SemanticConfiguration(
        name="default",
        prioritized_fields=SemanticPrioritizedFields(
            content_fields=[SemanticField(field_name="content")],
        ),
    )

    index = SearchIndex(
        name=index_name,
        fields=fields,
        vector_search=vector_search,
        semantic_search=SemanticSearch(
            default_configuration_name="default",
            configurations=[semantic_config],
        ),
    )

    index_client.create_or_update_index(index)
    logger.info("Index '%s' created/updated.", index_name)
