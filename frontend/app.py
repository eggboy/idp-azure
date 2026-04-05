"""Chainlit UI for the IDP Azure pipeline.

A standalone chat frontend that communicates with the IDP Azure REST API
over HTTP.  The UI and backend run as separate processes.

Run with::

    # 1. Start the backend first
    uv run python src/idp_azure/api/app.py          # uses IDP_API_PORT (default 8000)

    # 2. Then start the UI (from the frontend/ directory)
    cd frontend && uv run chainlit run app.py --port ${IDP_UI_PORT:-8001}

Configure via environment variables (or ``.env``)::

    IDP_API_PORT=8000    # backend port (used to derive IDP_API_URL if not set)
    IDP_UI_PORT=8001     # Chainlit UI port (passed to ``chainlit run --port``)
    IDP_API_URL=...      # full backend URL (overrides IDP_API_PORT)
"""

from __future__ import annotations

import json
import logging
import os

import chainlit as cl
import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

_api_port = os.getenv("IDP_API_PORT", "8000")
API_BASE_URL = os.getenv("IDP_API_URL", f"http://localhost:{_api_port}")

SUPPORTED_EXTENSIONS: set[str] = {
    ".pdf",
    ".docx",
    ".pptx",
    ".xlsx",
    ".csv",
    ".html",
    ".htm",
    ".png",
    ".jpg",
    ".jpeg",
    ".tiff",
    ".bmp",
    ".txt",
    ".md",
}

SUPPORTED_MIME_TYPES: dict[str, str] = {
    ".pdf": "PDF",
    ".docx": "Word",
    ".pptx": "PowerPoint",
    ".xlsx": "Excel",
    ".csv": "CSV",
    ".html": "HTML",
    ".htm": "HTML",
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".tiff": "TIFF",
    ".bmp": "BMP",
    ".txt": "Text",
    ".md": "Markdown",
}


async def _check_backend_health() -> dict | None:
    """Check if the backend API is reachable."""
    try:
        async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=5) as client:
            resp = await client.get("/api/health")
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        logger.warning("Backend health check failed: %s", e)
        return None


async def _upload_document(file_path: str, filename: str) -> dict:
    """Upload a document to the backend API (non-streaming fallback)."""
    async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=300) as client:
        with open(file_path, "rb") as f:
            resp = await client.post(
                "/api/documents",
                files={"file": (filename, f)},
            )
        resp.raise_for_status()
        return resp.json()


STAGE_EMOJI: dict[str, str] = {
    "extracting": "🔍",
    "chunking": "✂️",
    "cleanup": "🧹",
    "indexing": "📇",
}


async def _upload_document_stream(
    file_path: str,
    filename: str,
    msg: cl.Message,
) -> dict | None:
    """Upload a document and stream ingestion progress via SSE.

    Updates *msg* in-place at each pipeline stage.  Returns the
    ``complete`` payload dict, or ``None`` on error.
    """
    result: dict | None = None
    async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=600) as client:
        with open(file_path, "rb") as f:
            async with client.stream(
                "POST",
                "/api/documents/stream",
                files={"file": (filename, f)},
                headers={"Accept": "text/event-stream"},
            ) as resp:
                resp.raise_for_status()
                event_type = ""
                async for line in resp.aiter_lines():
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        raw = line[5:].strip()
                        if not raw:
                            continue
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            continue

                        if event_type == "progress":
                            stage = data.get("stage", "")
                            emoji = STAGE_EMOJI.get(stage, "⏳")
                            detail = data.get("message", "")
                            msg.content = f"{emoji} {detail}"
                            await msg.update()

                        elif event_type == "complete":
                            result = data
                            break

                        elif event_type == "error":
                            detail = data.get("detail", "Unknown error")
                            msg.content = f"❌ **Failed:** {detail}"
                            await msg.update()
                            break
                    elif line == "":
                        event_type = ""
    return result


async def _stream_agent_response(question: str, msg: cl.Message) -> None:
    """Stream the agent response from the backend SSE endpoint."""
    session_id = cl.user_session.get("agent_session_id")
    payload: dict = {"question": question}
    if session_id:
        payload["session_id"] = session_id

    async with httpx.AsyncClient(base_url=API_BASE_URL, timeout=120) as client:  # noqa: SIM117
        async with client.stream(
            "POST",
            "/api/agent",
            json=payload,
            headers={"Accept": "text/event-stream"},
        ) as resp:
            resp.raise_for_status()
            event_type = ""
            data_lines: list[str] = []
            done = False
            try:
                async for line in resp.aiter_lines():
                    if done:
                        continue
                    if line.startswith("event:"):
                        event_type = line[6:].strip()
                    elif line.startswith("data:"):
                        # SSE spec: strip exactly one leading space after "data:"
                        payload_line = line[5:]
                        if payload_line.startswith(" "):
                            payload_line = payload_line[1:]
                        data_lines.append(payload_line)
                    elif line == "":
                        # Empty line = event boundary — process accumulated data
                        data = "\n".join(data_lines)
                        data_lines.clear()

                        if event_type == "session" and data:
                            try:
                                info = json.loads(data)
                                cl.user_session.set(
                                    "agent_session_id", info.get("session_id")
                                )
                            except json.JSONDecodeError:
                                pass
                        elif event_type == "token":
                            if data:
                                await msg.stream_token(data)
                        elif event_type == "done":
                            done = True
                        elif event_type == "error":
                            try:
                                err = json.loads(data)
                                if err.get("error") == "SessionExpired":
                                    cl.user_session.set("agent_session_id", None)
                            except json.JSONDecodeError:
                                pass
                            msg.content += f"\n\n❌ **Error:** {data}"
                            done = True

                        event_type = ""
            except httpx.RemoteProtocolError:
                pass


# ------------------------------------------------------------------
# Chainlit lifecycle
# ------------------------------------------------------------------


@cl.on_chat_start
async def on_chat_start():
    """Check backend connectivity on session start."""
    health = await _check_backend_health()

    if health is None:
        await cl.Message(
            content=(
                "⚠️ **Cannot reach the backend API**\n\n"
                f"Expected at: `{API_BASE_URL}`\n\n"
                "Make sure the backend is running:\n"
                "```\n"
                "uv run fastapi dev src/idp_azure/api/app.py\n"
                "```\n\n"
                "Or set `IDP_API_URL` in your `.env` file to point to the backend."
            ),
        ).send()
        return

    if not health.get("ingestion_ready") or not health.get("agent_ready"):
        issues = []
        if not health.get("ingestion_ready"):
            issues.append("Ingestion service")
        if not health.get("agent_ready"):
            issues.append("Agent")
        await cl.Message(
            content=(
                "⚠️ **Backend partially available**\n\n"
                f"Unavailable: {', '.join(issues)}\n\n"
                "Check the backend logs and your `.env` configuration."
            ),
        ).send()
        return

    supported = ", ".join(sorted(set(SUPPORTED_MIME_TYPES.values())))
    await cl.Message(
        content=(
            "👋 **Welcome to IDP Azure — Document Assistant**\n\n"
            "I can help you process and query your documents.\n\n"
            "**What you can do:**\n"
            f"- 📎 **Upload documents** — drag & drop or use the attachment icon "
            f"({supported})\n"
            "- 💬 **Ask questions** — I'll search your indexed documents and "
            "provide answers with citations\n\n"
            "Upload a document to get started, or ask a question about "
            "already-indexed documents."
        ),
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle file uploads and/or text queries via the backend API."""
    from pathlib import Path

    # --- Phase 1: Upload files via REST API --------------------------------

    files_ingested = 0

    for element in message.elements or []:
        file_path_str = getattr(element, "path", None)
        if not file_path_str:
            continue

        original_name = getattr(element, "name", Path(file_path_str).name)
        original_suffix = Path(original_name).suffix.lower()

        if original_suffix not in SUPPORTED_EXTENSIONS:
            await cl.Message(
                content=(
                    f"⚠️ **Unsupported file type:** `{original_name}` "
                    f"(`{original_suffix}`). Supported: "
                    f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
                ),
            ).send()
            continue

        processing_msg = cl.Message(content=f"⏳ Processing **{original_name}** …")
        await processing_msg.send()

        try:
            result = await _upload_document_stream(file_path_str, original_name, processing_msg)
            if result:
                chunks = result.get("chunks_indexed", 0)
                processing_msg.content = f"✅ **{original_name}** — indexed **{chunks}** chunks successfully!"
                await processing_msg.update()
                files_ingested += 1
        except httpx.HTTPStatusError as e:
            detail = e.response.json().get("detail", str(e)) if e.response else str(e)
            processing_msg.content = f"❌ **Failed to process {original_name}:** {detail}"
            await processing_msg.update()
        except Exception as e:
            logger.exception("Error uploading %s", original_name)
            processing_msg.content = f"❌ **Error processing {original_name}:** {type(e).__name__}: {e}"
            await processing_msg.update()

    # --- Phase 2: Stream agent response via SSE ----------------------------

    query = message.content.strip()
    if not query:
        if files_ingested == 0 and not message.elements:
            await cl.Message(
                content="Please upload a document or type a question.",
            ).send()
        return

    response_msg = cl.Message(content="")
    await response_msg.send()

    try:
        await _stream_agent_response(query, response_msg)
        await response_msg.update()
    except httpx.HTTPStatusError as e:
        detail = e.response.json().get("detail", str(e)) if e.response else str(e)
        response_msg.content = f"❌ **Error:** {detail}"
        await response_msg.update()
    except Exception as e:
        logger.exception("Agent streaming error")
        response_msg.content = f"❌ **Error:** {type(e).__name__}: {e}"
        await response_msg.update()
