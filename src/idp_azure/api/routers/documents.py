"""Document management and setup endpoints."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import APIRouter, UploadFile
from sse_starlette.sse import EventSourceResponse

from idp_azure.api.dependencies import DocumentDep, IngestionDep, SetupDep
from idp_azure.api.models import (
    DeleteResponse,
    IngestResponse,
    ListDocumentsResponse,
    PurgeResponse,
)
from idp_azure.ingestion.router import SUPPORTED_EXTENSIONS

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["documents"])


@router.post(
    "/setup",
    tags=["admin"],
)
def setup_infrastructure(setup_service: SetupDep):
    """Create search index, knowledge source, and knowledge base (one-time)."""
    setup_service.provision()
    return {"status": "ok", "message": "Search infrastructure created."}


@router.post(
    "/documents",
    response_model=IngestResponse,
    status_code=201,
    responses={400: {"description": "Unsupported file type"}},
)
def upload_document(
    file: UploadFile,
    ingestion_service: IngestionDep,
) -> IngestResponse:
    """Upload and ingest a document into the search index."""
    original_name = file.filename or "upload"
    suffix = Path(original_name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail=(f"Unsupported file type: '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"),
        )

    tmp_dir = tempfile.mkdtemp()
    try:
        tmp_path = Path(tmp_dir) / original_name
        with tmp_path.open("wb") as f:
            shutil.copyfileobj(file.file, f)

        count = ingestion_service.ingest(tmp_path)
        return IngestResponse(source_file=original_name, chunks_indexed=count)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@router.post(
    "/documents/stream",
    responses={200: {"description": "SSE stream of ingestion progress events"}},
)
async def upload_document_stream(
    file: UploadFile,
    ingestion_service: IngestionDep,
) -> EventSourceResponse:
    """Upload and ingest a document, streaming progress via SSE.

    Events emitted:

    - ``event: progress`` — pipeline stage update (extracting, chunking, cleanup, indexing)
    - ``event: complete`` — ingestion finished successfully
    - ``event: error``    — an error occurred during processing
    """
    original_name = file.filename or "upload"
    suffix = Path(original_name).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        from fastapi import HTTPException

        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: '{suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    # Save upload to a temp file *before* returning the streaming response
    # so the upload completes first.
    tmp_dir = tempfile.mkdtemp()
    safe_name = Path(original_name).name
    tmp_path = Path(tmp_dir) / safe_name
    with tmp_path.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    async def _stream() -> AsyncIterator[dict]:
        queue: asyncio.Queue[dict | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_progress(stage: str, message: str) -> None:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"event": "progress", "data": json.dumps({"stage": stage, "message": message})},
            )

        def _run_ingest() -> None:
            try:
                count = ingestion_service.ingest(tmp_path, on_progress=on_progress)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "event": "complete",
                        "data": json.dumps({"source_file": original_name, "chunks_indexed": count}),
                    },
                )
            except Exception as exc:
                logger.exception("Streaming ingestion failed for %s", original_name)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {
                        "event": "error",
                        "data": json.dumps({"error": type(exc).__name__, "detail": str(exc)}),
                    },
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, _run_ingest)

        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return EventSourceResponse(_stream())


@router.delete(
    "/documents/{source_file}",
    response_model=DeleteResponse,
)
def delete_document(source_file: str, document_service: DocumentDep) -> DeleteResponse:
    """Delete all chunks for a document from the search index."""
    count = document_service.delete(source_file)
    return DeleteResponse(source_file=source_file, chunks_deleted=count)


@router.delete(
    "/documents",
    response_model=PurgeResponse,
    tags=["admin"],
)
def purge_index(document_service: DocumentDep) -> PurgeResponse:
    """Delete all documents from the search index."""
    count = document_service.delete_all()
    return PurgeResponse(chunks_deleted=count)


@router.get(
    "/documents",
    response_model=ListDocumentsResponse,
)
def list_documents(document_service: DocumentDep) -> ListDocumentsResponse:
    """List all documents currently indexed."""
    from idp_azure.api.models import IndexedDocument

    docs = document_service.list_documents()
    return ListDocumentsResponse(
        documents=[IndexedDocument(source_file=d.source_file, chunk_count=d.chunk_count) for d in docs]
    )
