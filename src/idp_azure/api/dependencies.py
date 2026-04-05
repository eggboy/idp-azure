"""FastAPI dependency injection for application services."""

from __future__ import annotations

from typing import Annotated

from agent_framework import Agent
from fastapi import Depends, HTTPException, Request

from idp_azure.application.document_service import DocumentService
from idp_azure.application.ingestion_service import IngestionService
from idp_azure.application.query_service import QueryService
from idp_azure.application.setup_service import SetupService


def _get_ingestion_service(request: Request) -> IngestionService:
    service: IngestionService | None = request.app.state.ingestion_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Ingestion service is not available. Check server startup logs.",
        )
    return service


def _get_document_service(request: Request) -> DocumentService:
    service: DocumentService | None = request.app.state.document_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Document service is not available. Check server startup logs.",
        )
    return service


def _get_query_service(request: Request) -> QueryService:
    service: QueryService | None = request.app.state.query_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Query service is not available. Check server startup logs.",
        )
    return service


def _get_setup_service(request: Request) -> SetupService:
    service: SetupService | None = request.app.state.setup_service
    if service is None:
        raise HTTPException(
            status_code=503,
            detail="Setup service is not available. Check server startup logs.",
        )
    return service


def _get_agent(request: Request) -> Agent:
    agent: Agent | None = request.app.state.agent
    if agent is None:
        raise HTTPException(
            status_code=503,
            detail="Agent is not available. Check server startup logs.",
        )
    return agent


IngestionDep = Annotated[IngestionService, Depends(_get_ingestion_service)]
DocumentDep = Annotated[DocumentService, Depends(_get_document_service)]
QueryDep = Annotated[QueryService, Depends(_get_query_service)]
SetupDep = Annotated[SetupService, Depends(_get_setup_service)]
AgentDep = Annotated[Agent, Depends(_get_agent)]
