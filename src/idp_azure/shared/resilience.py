"""Retry and timeout utilities for Azure API calls.

Provides a decorator for exponential-backoff retries on transient
HTTP errors (429, 503, 504) and connection failures.
"""

from __future__ import annotations

import functools
import logging
import time
from typing import TypeVar

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
RETRY_BACKOFF = 2  # seconds, doubles each retry

F = TypeVar("F")


def retry_on_transient(
    max_retries: int = MAX_RETRIES,
    backoff: float = RETRY_BACKOFF,
):
    """Retry decorator with exponential backoff for transient Azure errors.

    Retries on: 429 (rate limit), 503 (service unavailable), 504 (timeout),
    and connection errors.
    """

    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception: Exception | None = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as exc:
                    error_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                    is_transient = error_code in (429, 503, 504) or "connection" in str(exc).lower()
                    if not is_transient or attempt == max_retries:
                        raise
                    wait = backoff * (2**attempt)
                    logger.warning(
                        "Transient error (attempt %d/%d), retrying in %.1fs: %s",
                        attempt + 1,
                        max_retries,
                        wait,
                        exc,
                    )
                    last_exception = exc
                    time.sleep(wait)
            if last_exception:
                raise last_exception

        return wrapper  # type: ignore[return-value]

    return decorator
