"""Tests for configuration loading and caching."""

from __future__ import annotations

import pytest

from idp_azure.config import Settings, get_settings


class TestGetSettings:
    """Tests for get_settings() with environment variables."""

    def test_loads_from_env(self, mock_env):
        settings = get_settings()

        assert settings.openai.endpoint == "https://test.openai.azure.com"
        assert settings.content_understanding.endpoint == "https://test.cognitiveservices.azure.com"
        assert settings.search.endpoint == "https://test.search.windows.net"
        assert settings.search.index_name == "test-index"

    def test_caches_result(self, mock_env):
        s1 = get_settings()
        s2 = get_settings()
        assert s1 is s2

    def test_cache_clear_allows_reload(self, mock_env, monkeypatch):
        s1 = get_settings()
        get_settings.cache_clear()

        monkeypatch.setenv("AZURE_SEARCH_INDEX_NAME", "new-index")
        s2 = get_settings()

        assert s1.search.index_name == "test-index"
        assert s2.search.index_name == "new-index"

    def test_missing_required_env_raises(self, mock_env, monkeypatch):
        monkeypatch.delenv("AZURE_OPENAI_ENDPOINT")

        with pytest.raises((KeyError, Exception)):
            get_settings()

    def test_optional_di_endpoint(self, mock_env):
        settings = get_settings()
        assert settings.document_intelligence.endpoint is None

    def test_defaults_applied(self, mock_env):
        settings = get_settings()
        assert settings.search.knowledge_base_name == "idp-knowledge-base"
        assert settings.openai.api_version == "2025-03-01-preview"
        assert settings.openai.embedding_deployment == "text-embedding-3-large"

    def test_enrichment_defaults_disabled(self, mock_env):
        settings = get_settings()
        assert settings.enrichment.enabled is False
        assert settings.enrichment.deployment is None
        assert settings.enrichment.max_concurrent == 5

    def test_enrichment_enabled_from_env(self, mock_env, monkeypatch):
        monkeypatch.setenv("CONTEXTUAL_ENRICHMENT_ENABLED", "true")
        monkeypatch.setenv("CONTEXTUAL_ENRICHMENT_DEPLOYMENT", "gpt-4")
        monkeypatch.setenv("CONTEXTUAL_ENRICHMENT_MAX_CONCURRENT", "10")
        settings = get_settings()
        assert settings.enrichment.enabled is True
        assert settings.enrichment.deployment == "gpt-4"
        assert settings.enrichment.max_concurrent == 10


class TestSettingsExplicit:
    """Tests for constructing Settings explicitly (not from env)."""

    def test_explicit_construction(self):
        from idp_azure.config import (
            AzureOpenAISettings,
            ContentUnderstandingSettings,
            DocumentIntelligenceSettings,
            EnrichmentSettings,
            FoundrySettings,
            SearchSettings,
        )

        settings = Settings(
            openai=AzureOpenAISettings(endpoint="https://openai.example.com"),
            content_understanding=ContentUnderstandingSettings(endpoint="https://cu.example.com"),
            document_intelligence=DocumentIntelligenceSettings(),
            search=SearchSettings(endpoint="https://search.example.com"),
            foundry=FoundrySettings(),
            enrichment=EnrichmentSettings(),
        )
        assert settings.openai.endpoint == "https://openai.example.com"
        assert settings.document_intelligence.endpoint is None
        assert settings.enrichment.enabled is False
