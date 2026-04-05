"""Shared test fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    """Clear the lru_cache on get_settings between tests."""
    from idp_azure.config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def tmp_file(tmp_path: Path) -> Path:
    """Create a temporary PDF file for testing."""
    f = tmp_path / "test.pdf"
    f.write_bytes(b"%PDF-1.4 fake content")
    return f


@pytest.fixture
def tmp_txt_file(tmp_path: Path) -> Path:
    """Create a temporary text file for testing."""
    f = tmp_path / "test.txt"
    f.write_text("Hello, world!")
    return f


@pytest.fixture
def empty_file(tmp_path: Path) -> Path:
    """Create an empty file for testing."""
    f = tmp_path / "empty.pdf"
    f.write_bytes(b"")
    return f


@pytest.fixture
def mock_env(monkeypatch: pytest.MonkeyPatch):
    """Set minimal environment variables for Settings.

    Also clears any real env vars from .env to ensure test isolation.
    """
    # Clear vars that might leak from a real .env
    for key in [
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_DEPLOYMENT_NAME",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        "AZURE_OPENAI_VISION_DEPLOYMENT",
        "AZURE_OPENAI_QUERY_PLANNING_DEPLOYMENT",
        "AZURE_OPENAI_QUERY_PLANNING_MODEL",
        "CONTENTUNDERSTANDING_ENDPOINT",
        "CONTENTUNDERSTANDING_KEY",
        "DOCUMENT_INTELLIGENCE_ENDPOINT",
        "DOCUMENT_INTELLIGENCE_KEY",
        "AZURE_SEARCH_ENDPOINT",
        "AZURE_SEARCH_INDEX_NAME",
        "AZURE_SEARCH_ADMIN_KEY",
        "AZURE_SEARCH_KNOWLEDGE_BASE",
        "AZURE_SEARCH_KNOWLEDGE_SOURCE",
        "AZURE_AI_PROJECT_ENDPOINT",
    ]:
        monkeypatch.delenv(key, raising=False)

    env_vars = {
        "AZURE_OPENAI_ENDPOINT": "https://test.openai.azure.com",
        "AZURE_OPENAI_API_KEY": "test-key",
        "CONTENTUNDERSTANDING_ENDPOINT": "https://test.cognitiveservices.azure.com",
        "AZURE_SEARCH_ENDPOINT": "https://test.search.windows.net",
        "AZURE_SEARCH_INDEX_NAME": "test-index",
    }
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)
    return env_vars


@pytest.fixture
def mock_app(mock_env):
    """Create a FastAPI test app with mocked services."""
    from idp_azure.api.app import create_app

    app = create_app()

    app.state.ingestion_service = MagicMock()
    app.state.document_service = MagicMock()
    app.state.query_service = MagicMock()
    app.state.setup_service = MagicMock()
    app.state.agent = MagicMock()

    return app
