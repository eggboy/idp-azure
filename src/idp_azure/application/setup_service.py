"""Application service for one-time search infrastructure provisioning."""

from __future__ import annotations

import logging

from idp_azure.config import Settings, get_settings
from idp_azure.ingestion.content_understanding import (
    CUSTOM_ANALYZER_ID,
    create_cu_client,
    ensure_custom_analyzer,
)
from idp_azure.search.index import create_search_index
from idp_azure.search.knowledge import create_knowledge_base, create_knowledge_source

logger = logging.getLogger(__name__)


class SetupService:
    """Create Azure AI Search infrastructure (index, knowledge source, knowledge base).

    Usage::

        service = SetupService()
        service.provision()
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def provision(self) -> None:
        """Create search index, knowledge source, and knowledge base."""
        s = self._settings

        # The integrated vectorizer needs the actual Foundry / AOAI resource
        # endpoint (not APIM) and authenticates via the search service's
        # system-assigned managed identity.
        vectorizer_endpoint = s.search.vectorizer_aoai_endpoint
        if not vectorizer_endpoint and s.foundry.project_endpoint:
            # Extract Foundry resource base from project URL:
            # https://<resource>.services.ai.azure.com/api/projects/<project>
            # → https://<resource>.services.ai.azure.com
            import re

            m = re.match(r"(https://[^/]+\.services\.ai\.azure\.com)", s.foundry.project_endpoint)
            if m:
                vectorizer_endpoint = m.group(1)
        if not vectorizer_endpoint:
            vectorizer_endpoint = s.openai.endpoint

        create_search_index(
            endpoint=s.search.endpoint,
            index_name=s.search.index_name,
            aoai_endpoint=vectorizer_endpoint,
            aoai_embedding_deployment=s.openai.embedding_deployment,
        )

        create_knowledge_source(
            endpoint=s.search.endpoint,
            index_name=s.search.index_name,
            knowledge_source_name=s.search.knowledge_source_name,
            admin_key=s.search.admin_key,
        )

        create_knowledge_base(
            endpoint=s.search.endpoint,
            aoai_endpoint=s.openai.endpoint,
            knowledge_base_name=s.search.knowledge_base_name,
            knowledge_source_name=s.search.knowledge_source_name,
            aoai_gpt_deployment=s.openai.query_planning_deployment,
            aoai_gpt_model=s.openai.query_planning_model,
            aoai_api_key=s.openai.api_key,
            admin_key=s.search.admin_key,
        )
        logger.info("Search infrastructure ready.")

    def provision_analyzer(self) -> str:
        """Create the IDP custom CU analyzer for figure analysis and noise filtering.

        Returns the analyzer ID.  Safe to call multiple times — skips
        creation if the analyzer already exists.
        """
        cu = self._settings.content_understanding
        client = create_cu_client(endpoint=cu.endpoint, key=cu.key)
        analyzer_id = ensure_custom_analyzer(client, CUSTOM_ANALYZER_ID)
        logger.info("CU analyzer ready: %s", analyzer_id)
        return analyzer_id
