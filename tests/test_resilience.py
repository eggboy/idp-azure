"""Tests for the retry_on_transient decorator."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from idp_azure.shared.resilience import retry_on_transient


class TestRetryOnTransient:
    """Tests for exponential backoff retry behavior."""

    def test_success_no_retry(self):
        func = MagicMock(return_value="ok")
        decorated = retry_on_transient(max_retries=3)(func)

        result = decorated()

        assert result == "ok"
        assert func.call_count == 1

    @patch("idp_azure.shared.resilience.time.sleep")
    def test_retries_on_429(self, mock_sleep: MagicMock):
        exc = Exception("rate limit")
        exc.status_code = 429  # type: ignore[attr-defined]

        func = MagicMock(side_effect=[exc, exc, "ok"])
        decorated = retry_on_transient(max_retries=3, backoff=1)(func)

        result = decorated()

        assert result == "ok"
        assert func.call_count == 3
        assert mock_sleep.call_count == 2

    @patch("idp_azure.shared.resilience.time.sleep")
    def test_retries_on_503(self, mock_sleep: MagicMock):
        exc = Exception("unavailable")
        exc.status_code = 503  # type: ignore[attr-defined]

        func = MagicMock(side_effect=[exc, "ok"])
        decorated = retry_on_transient(max_retries=3, backoff=1)(func)

        result = decorated()

        assert result == "ok"
        assert func.call_count == 2

    @patch("idp_azure.shared.resilience.time.sleep")
    def test_retries_on_connection_error(self, mock_sleep: MagicMock):
        func = MagicMock(side_effect=[ConnectionError("connection refused"), "ok"])
        decorated = retry_on_transient(max_retries=3, backoff=1)(func)

        result = decorated()

        assert result == "ok"
        assert func.call_count == 2

    def test_does_not_retry_non_transient(self):
        func = MagicMock(side_effect=ValueError("bad input"))
        decorated = retry_on_transient(max_retries=3)(func)

        with pytest.raises(ValueError, match="bad input"):
            decorated()

        assert func.call_count == 1

    @patch("idp_azure.shared.resilience.time.sleep")
    def test_raises_after_max_retries(self, mock_sleep: MagicMock):
        exc = Exception("rate limit")
        exc.status_code = 429  # type: ignore[attr-defined]

        func = MagicMock(side_effect=exc)
        decorated = retry_on_transient(max_retries=2, backoff=1)(func)

        with pytest.raises(Exception, match="rate limit"):
            decorated()

        assert func.call_count == 3  # initial + 2 retries

    @patch("idp_azure.shared.resilience.time.sleep")
    def test_exponential_backoff(self, mock_sleep: MagicMock):
        exc = Exception("rate limit")
        exc.status_code = 429  # type: ignore[attr-defined]

        func = MagicMock(side_effect=[exc, exc, exc, "ok"])
        decorated = retry_on_transient(max_retries=3, backoff=2)(func)

        decorated()

        # backoff * 2^attempt: 2*1=2, 2*2=4, 2*4=8
        calls = [c.args[0] for c in mock_sleep.call_args_list]
        assert calls == [2, 4, 8]
