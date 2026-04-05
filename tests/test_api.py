"""Tests for the FastAPI REST API endpoints."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from starlette.testclient import TestClient

from idp_azure.api.app import create_app


@pytest.fixture
def app(mock_env):
    """Create a test app with mocked services."""
    app = create_app()
    app.state.ingestion_service = MagicMock()
    app.state.document_service = MagicMock()
    app.state.query_service = MagicMock()
    app.state.setup_service = MagicMock()
    app.state.agent = MagicMock()
    return app


@pytest.fixture
def client(app) -> TestClient:
    """Create a synchronous test client."""
    return TestClient(app, raise_server_exceptions=False)


class TestHealthEndpoint:
    """Tests for GET /api/health."""

    def test_all_services_ready(self, client):
        resp = client.get("/api/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["ingestion_ready"] is True
        assert data["agent_ready"] is True

    def test_partial_readiness(self, client, app):
        app.state.agent = None
        resp = client.get("/api/health")
        data = resp.json()
        assert data["agent_ready"] is False
        assert data["ingestion_ready"] is True


class TestSetupEndpoint:
    """Tests for POST /api/setup."""

    def test_setup_calls_provision(self, client, app):
        resp = client.post("/api/setup")
        assert resp.status_code == 200
        app.state.setup_service.provision.assert_called_once()

    def test_setup_unavailable(self, client, app):
        app.state.setup_service = None
        resp = client.post("/api/setup")
        assert resp.status_code == 503


class TestDocumentsEndpoint:
    """Tests for /api/documents endpoints."""

    def test_list_documents(self, client, app):
        from idp_azure.application.document_service import IndexedDocument

        app.state.document_service.list_documents.return_value = [
            IndexedDocument(source_file="report.pdf", chunk_count=10),
            IndexedDocument(source_file="notes.txt", chunk_count=3),
        ]

        resp = client.get("/api/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["documents"]) == 2
        assert data["documents"][0]["source_file"] == "report.pdf"

    def test_delete_document(self, client, app):
        app.state.document_service.delete.return_value = 5

        resp = client.delete("/api/documents/report.pdf")
        assert resp.status_code == 200
        data = resp.json()
        assert data["chunks_deleted"] == 5
        app.state.document_service.delete.assert_called_once_with("report.pdf")

    def test_upload_unsupported_type(self, client):
        resp = client.post(
            "/api/documents",
            files={"file": ("data.xyz", b"content", "application/octet-stream")},
        )
        assert resp.status_code == 400
        assert "Unsupported" in resp.json()["detail"]

    def test_upload_success(self, client, app):
        app.state.ingestion_service.ingest.return_value = 12

        resp = client.post(
            "/api/documents",
            files={"file": ("report.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert resp.status_code == 201
        data = resp.json()
        assert data["source_file"] == "report.pdf"
        assert data["chunks_indexed"] == 12


class TestQueryEndpoint:
    """Tests for POST /api/query."""

    def test_query_success(self, client, app):
        from idp_azure.domain.models import RetrievalResult

        app.state.query_service.query.return_value = RetrievalResult(
            content="The key metric is revenue growth.",
            references=[{"source_data": {"source_file": "report.pdf", "page_number": 3}}],
        )

        resp = client.post("/api/query", json={"question": "What are the key metrics?"})
        assert resp.status_code == 200
        data = resp.json()
        assert "revenue" in data["content"]
        assert len(data["references"]) == 1
        assert data["references"][0]["source_file"] == "report.pdf"
