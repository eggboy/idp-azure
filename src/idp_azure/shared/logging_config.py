"""Centralised logging configuration.

Separates *application* logs (``idp_azure.*``) from third-party / framework
logs so that ``IDP_LOG_LEVEL=DEBUG`` only makes **our** code verbose while
libraries like ``httpx``, ``azure-sdk``, ``openai``, and ``uvicorn`` stay
quiet.

Environment variables
---------------------
IDP_LOG_LEVEL
    Application log level (default ``INFO``).
IDP_LIB_LOG_LEVEL
    Third-party / root-logger level (default ``WARNING``).
    Set to ``DEBUG`` when you need to see what Azure SDK, OpenAI, or other
    libraries are doing under the hood.
IDP_LIB_LOG_SILENCE
    Comma-separated logger names to force to ``WARNING`` even when
    *IDP_LIB_LOG_LEVEL* is ``DEBUG``.  Useful for muting the extremely
    noisy transport/auth layers while still debugging higher-level libs.
    Set to an empty string (``""``) to un-silence everything.

    Default silenced loggers (see catalogue below)::

        httpx,httpcore,urllib3,asyncio,watchfiles,opentelemetry,msal

Third-party logger catalogue
-----------------------------
Libraries registered by this application, grouped by noise level at DEBUG:

**Extremely noisy** (default-silenced) — flood the console with per-request
transport details and make other logs unreadable:

    httpx / httpcore
        Every outgoing HTTP request and response including headers.
        Silenced by default.
    urllib3
        Low-level connection pool lifecycle (open, close, reuse).
        Silenced by default.
    asyncio
        Event-loop internals, selector polls, task scheduling.
        Silenced by default.
    msal
        Token cache lookups, OAuth2 handshake steps.
        Silenced by default.
    watchfiles
        File-system change events (noisy in ``--reload`` mode).
        Silenced by default.
    opentelemetry
        Span export batching, internal SDK state.
        Silenced by default.

**Useful for targeted debugging** (not silenced by default):

    azure
        Azure SDK pipeline: request policies, retry logic, auth flow.
        Covers azure-search-documents, azure-ai-documentintelligence,
        azure-ai-contentunderstanding, azure-identity, etc.
    openai
        OpenAI SDK: request/response payloads for chat completions and
        embeddings.
    agent_framework
        Microsoft Agent Framework: workflow execution, tool dispatch,
        orchestration steps.
    chonkie
        Chunking library internals.

**Low noise** (rarely need silencing):

    uvicorn
        ASGI server startup, shutdown, lifespan events.
    fastapi
        Router registration, middleware chain.
    sse_starlette
        Server-Sent Events streaming.
    dotenv
        .env file loading.
    tqdm / rich
        Progress bar rendering, console formatting.

Usage (call once, early)::

    from idp_azure.shared.logging_config import configure_logging

    configure_logging()                          # reads env vars
    configure_logging("DEBUG")                   # explicit app-level override

    # Debug Azure SDK but keep transport quiet:
    #   IDP_LIB_LOG_LEVEL=DEBUG  (uses default silence list)

    # Debug everything including httpx:
    #   IDP_LIB_LOG_LEVEL=DEBUG IDP_LIB_LOG_SILENCE=""
"""

from __future__ import annotations

import logging
import os

_APP_ROOT_LOGGER = "idp_azure"

# Loggers that are extremely noisy at DEBUG and almost never useful for
# debugging this application.  Silenced by default when IDP_LIB_LOG_LEVEL
# is lowered.
_DEFAULT_SILENCED = (
    "httpx",
    "httpcore",
    "urllib3",
    "asyncio",
    "watchfiles",
    "opentelemetry",
    "msal",
)


def configure_logging(
    level: str | int | None = None,
    *,
    lib_level: str | int | None = None,
    silence: list[str] | None = None,
    fmt: str = "%(levelname)s:%(name)s: %(message)s",
) -> None:
    """Set up logging with separate levels for app vs third-party code.

    Parameters
    ----------
    level:
        Application log level.  Resolved from ``IDP_LOG_LEVEL`` env var when
        ``None`` (default ``INFO``).
    lib_level:
        Third-party / root-logger level.  Resolved from ``IDP_LIB_LOG_LEVEL``
        env var when ``None`` (default ``WARNING``).
    silence:
        Logger names to force to ``WARNING`` regardless of *lib_level*.
        Resolved from ``IDP_LIB_LOG_SILENCE`` env var when ``None``
        (default: :data:`_DEFAULT_SILENCED`).  Pass an empty list to
        un-silence everything.
    fmt:
        Log record format string.
    """
    if level is None:
        level = os.getenv("IDP_LOG_LEVEL", "INFO").upper()
    if lib_level is None:
        lib_level = os.getenv("IDP_LIB_LOG_LEVEL", "WARNING").upper()
    if silence is None:
        silence = _silence_from_env()

    resolved_level = _resolve(level)
    resolved_lib = _resolve(lib_level)

    # Root logger → keeps third-party / framework noise quiet
    logging.basicConfig(level=resolved_lib, format=fmt, force=True)

    # App logger → user-requested verbosity
    logging.getLogger(_APP_ROOT_LOGGER).setLevel(resolved_level)

    # Reset any loggers silenced by a previous call so they inherit the
    # new root level.
    for name in _DEFAULT_SILENCED:
        logging.getLogger(name).setLevel(logging.NOTSET)

    # Pin silenced loggers to WARNING so they stay quiet even when the
    # root level is lowered to DEBUG.
    for name in silence:
        logging.getLogger(name).setLevel(logging.WARNING)


def _silence_from_env() -> list[str]:
    """Read ``IDP_LIB_LOG_SILENCE`` env var into a list of logger names."""
    raw = os.getenv("IDP_LIB_LOG_SILENCE")
    if raw is None:
        return list(_DEFAULT_SILENCED)
    # Explicit empty string → silence nothing
    if raw.strip() == "":
        return []
    return [name.strip() for name in raw.split(",") if name.strip()]


def _resolve(level: str | int) -> int:
    """Turn a level name or int into a numeric log level."""
    if isinstance(level, int):
        return level
    return getattr(logging, level.upper(), logging.INFO)
