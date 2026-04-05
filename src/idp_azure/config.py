"""Centralized configuration loaded from environment variables.

All Azure service settings are validated at startup so that missing
configuration fails fast instead of producing cryptic runtime errors.
"""

from __future__ import annotations

import os
from enum import StrEnum
from functools import lru_cache

from pydantic import BaseModel, Field, model_validator


class SearchMode(StrEnum):
    """Query retrieval strategy."""

    HYBRID = "hybrid"
    KNOWLEDGE_BASE = "knowledge_base"


class AzureOpenAISettings(BaseModel):
    """Azure OpenAI connection settings."""

    endpoint: str = Field(description="Azure OpenAI endpoint URL")
    api_key: str | None = Field(default=None, description="API key (omit for DefaultAzureCredential)")
    api_version: str = Field(default="2025-03-01-preview")
    deployment_name: str = Field(default="gpt-5.4-mini", description="Primary chat model deployment")
    embedding_deployment: str = Field(default="text-embedding-3-large")
    vision_deployment: str = Field(default="gpt-5.4-mini")
    query_planning_deployment: str = Field(default="gpt-5-mini")
    query_planning_model: str = Field(default="gpt-5-mini")


class ContentUnderstandingSettings(BaseModel):
    """Azure Content Understanding connection settings."""

    endpoint: str
    key: str | None = None
    analyzer_id: str = Field(
        default="prebuilt-documentSearch",
        description="Analyzer ID for document analysis. Use a custom analyzer ID for figure/noise metadata.",
    )


class DocumentIntelligenceSettings(BaseModel):
    """Azure Document Intelligence connection settings."""

    endpoint: str | None = None
    key: str | None = None


class SearchSettings(BaseModel):
    """Azure AI Search connection settings."""

    endpoint: str
    index_name: str = "idp-documents"
    admin_key: str | None = None
    knowledge_base_name: str = "idp-knowledge-base"
    knowledge_source_name: str = "idp-knowledge-source"
    search_mode: SearchMode = SearchMode.HYBRID
    vectorizer_aoai_endpoint: str | None = Field(
        default=None,
        description=(
            "Azure OpenAI endpoint for the integrated vectorizer "
            "(must be the actual resource URL, not APIM). "
            "Defaults to the Foundry project resource endpoint."
        ),
    )


class EnrichmentSettings(BaseModel):
    """Contextual enrichment settings (Anthropic-style context prepending)."""

    enabled: bool = Field(default=False, description="Enable contextual enrichment during ingestion")
    deployment: str | None = Field(default=None, description="LLM deployment for enrichment (defaults to primary chat)")
    max_concurrent: int = Field(default=5, ge=1, le=20, description="Max concurrent LLM calls for chunk enrichment")


class FoundrySettings(BaseModel):
    """Microsoft Foundry project settings."""

    project_endpoint: str | None = None


class Settings(BaseModel):
    """Root configuration aggregating all Azure service settings."""

    openai: AzureOpenAISettings
    content_understanding: ContentUnderstandingSettings
    document_intelligence: DocumentIntelligenceSettings
    search: SearchSettings
    foundry: FoundrySettings
    enrichment: EnrichmentSettings = Field(default_factory=EnrichmentSettings)

    @model_validator(mode="before")
    @classmethod
    def _load_from_env(cls, values: dict) -> dict:
        """Populate fields from environment variables when not provided explicitly."""
        if values:
            return values

        return {
            "openai": AzureOpenAISettings(
                endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
                api_key=os.getenv("AZURE_OPENAI_API_KEY"),
                api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2025-03-01-preview"),
                deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-5.4-mini"),
                embedding_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large"),
                vision_deployment=os.getenv("AZURE_OPENAI_VISION_DEPLOYMENT", "gpt-5.4-mini"),
                query_planning_deployment=os.getenv("AZURE_OPENAI_QUERY_PLANNING_DEPLOYMENT", "gpt-5-mini"),
                query_planning_model=os.getenv("AZURE_OPENAI_QUERY_PLANNING_MODEL", "gpt-5-mini"),
            ),
            "content_understanding": ContentUnderstandingSettings(
                endpoint=os.environ["CONTENTUNDERSTANDING_ENDPOINT"],
                key=os.getenv("CONTENTUNDERSTANDING_KEY"),
                analyzer_id=os.getenv("CONTENTUNDERSTANDING_ANALYZER_ID", "prebuilt-documentSearch"),
            ),
            "document_intelligence": DocumentIntelligenceSettings(
                endpoint=os.getenv("DOCUMENT_INTELLIGENCE_ENDPOINT"),
                key=os.getenv("DOCUMENT_INTELLIGENCE_KEY"),
            ),
            "search": SearchSettings(
                endpoint=os.environ["AZURE_SEARCH_ENDPOINT"],
                index_name=os.getenv("AZURE_SEARCH_INDEX_NAME", "idp-documents"),
                admin_key=os.getenv("AZURE_SEARCH_ADMIN_KEY"),
                knowledge_base_name=os.getenv("AZURE_SEARCH_KNOWLEDGE_BASE", "idp-knowledge-base"),
                knowledge_source_name=os.getenv("AZURE_SEARCH_KNOWLEDGE_SOURCE", "idp-knowledge-source"),
                search_mode=SearchMode(os.getenv("SEARCH_MODE", "hybrid")),
                vectorizer_aoai_endpoint=os.getenv("AZURE_SEARCH_VECTORIZER_AOAI_ENDPOINT"),
            ),
            "foundry": FoundrySettings(
                project_endpoint=os.getenv("AZURE_AI_PROJECT_ENDPOINT"),
            ),
            "enrichment": EnrichmentSettings(
                enabled=os.getenv("CONTEXTUAL_ENRICHMENT_ENABLED", "").lower() in ("1", "true", "yes"),
                deployment=os.getenv("CONTEXTUAL_ENRICHMENT_DEPLOYMENT"),
                max_concurrent=int(os.getenv("CONTEXTUAL_ENRICHMENT_MAX_CONCURRENT", "5")),
            ),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings (loaded once from env).

    Callers must ensure ``load_dotenv()`` has been called at the entry
    point before invoking this function.
    """
    return Settings()
