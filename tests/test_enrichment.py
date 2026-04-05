"""Tests for contextual enrichment module."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from idp_azure.chunking.enrichment import (
    _build_context_system_prompt,
    _truncate_for_context,
    enrich_chunks,
    generate_chunk_contexts,
    generate_document_summary,
)
from idp_azure.domain.models import Chunk

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(id=chunk_id, text=text, token_count=10, source_file="test.pdf", file_type="pdf")


def _make_mock_client(responses: list[str]) -> MagicMock:
    """Create a mock AzureOpenAI client that returns predefined responses."""
    client = MagicMock()
    call_count = {"n": 0}

    def _create(**kwargs):
        idx = min(call_count["n"], len(responses) - 1)
        call_count["n"] += 1
        choice = MagicMock()
        choice.message.content = responses[idx]
        result = MagicMock()
        result.choices = [choice]
        return result

    client.chat.completions.create.side_effect = _create
    return client


# ---------------------------------------------------------------------------
# _build_context_system_prompt
# ---------------------------------------------------------------------------


class TestBuildContextSystemPrompt:
    def test_includes_summary(self):
        prompt = _build_context_system_prompt("This is a financial report about Q3.")
        assert "This is a financial report about Q3." in prompt

    def test_includes_injection_guard(self):
        prompt = _build_context_system_prompt("summary")
        assert "data" in prompt.lower()
        assert "instructions" in prompt.lower()

    def test_includes_few_shot_examples(self):
        prompt = _build_context_system_prompt("summary")
        assert "Example 1" in prompt
        assert "Example 7" in prompt

    def test_exceeds_cache_threshold(self):
        """System prompt should exceed 1,024 tokens for prompt caching.

        We approximate at 4 chars/token — the prompt must exceed ~4,096
        chars to reliably cross the 1,024-token threshold.
        """
        prompt = _build_context_system_prompt("A short summary.")
        # Conservative: even with a short summary the prompt should be long enough.
        assert len(prompt) > 4_000, (
            f"System prompt is {len(prompt)} chars — may not reach "
            f"1,024-token prompt caching threshold"
        )


# ---------------------------------------------------------------------------
# _truncate_for_context
# ---------------------------------------------------------------------------


class TestTruncateForContext:
    def test_short_text_unchanged(self):
        assert _truncate_for_context("hello") == "hello"

    def test_long_text_truncated(self):
        long_text = "x" * 300_000
        result = _truncate_for_context(long_text, max_tokens=100)
        assert len(result) < len(long_text)
        assert result.endswith("[…truncated]")

    def test_exact_boundary(self):
        text = "a" * 400  # 100 tokens x 4 chars
        assert _truncate_for_context(text, max_tokens=100) == text


# ---------------------------------------------------------------------------
# generate_document_summary
# ---------------------------------------------------------------------------


class TestGenerateDocumentSummary:
    def test_returns_summary(self):
        client = _make_mock_client(["This is a financial report about Q3 earnings."])
        result = generate_document_summary("Some document text", client, "gpt-4")

        assert result == "This is a financial report about Q3 earnings."
        client.chat.completions.create.assert_called_once()

    def test_strips_whitespace(self):
        client = _make_mock_client(["  Summary with spaces  \n"])
        result = generate_document_summary("text", client, "gpt-4")
        assert result == "Summary with spaces"

    def test_empty_response(self):
        client = _make_mock_client([""])
        result = generate_document_summary("text", client, "gpt-4")
        assert result == ""

    def test_none_content_returns_empty(self):
        client = MagicMock()
        choice = MagicMock()
        choice.message.content = None
        response = MagicMock()
        response.choices = [choice]
        client.chat.completions.create.return_value = response

        result = generate_document_summary("text", client, "gpt-4")
        assert result == ""

    def test_system_prompt_contains_injection_guard(self):
        client = _make_mock_client(["summary"])
        generate_document_summary("text", client, "gpt-4")

        call_args = client.chat.completions.create.call_args
        messages = call_args.kwargs["messages"]
        system_msg = messages[0]["content"]
        assert "data" in system_msg.lower()
        assert "instructions" in system_msg.lower()


# ---------------------------------------------------------------------------
# generate_chunk_contexts
# ---------------------------------------------------------------------------


class TestGenerateChunkContexts:
    def test_returns_keyed_by_chunk_id(self):
        chunks = [_make_chunk("c0", "chunk zero"), _make_chunk("c1", "chunk one")]
        client = _make_mock_client(["Context for c0", "Context for c1"])
        result = generate_chunk_contexts("doc summary", chunks, client, "gpt-4")

        assert set(result.keys()) == {"c0", "c1"}
        assert result["c0"] == "Context for c0"
        assert result["c1"] == "Context for c1"

    def test_single_chunk(self):
        chunks = [_make_chunk("only", "only chunk")]
        client = _make_mock_client(["The only context"])
        result = generate_chunk_contexts("summary", chunks, client, "gpt-4")
        assert result == {"only": "The only context"}

    def test_empty_chunks_list(self):
        client = _make_mock_client([])
        result = generate_chunk_contexts("summary", [], client, "gpt-4")
        assert result == {}

    @patch("idp_azure.chunking.enrichment._generate_single_context")
    def test_per_chunk_failure_returns_empty_context(self, mock_gen):
        mock_gen.side_effect = [RuntimeError("API error"), "good context"]
        chunks = [_make_chunk("fail", "bad"), _make_chunk("ok", "good")]

        result = generate_chunk_contexts("summary", chunks, MagicMock(), "gpt-4")

        assert result["fail"] == ""
        assert result["ok"] == "good context"

    @patch("idp_azure.chunking.enrichment._generate_single_context")
    def test_all_chunks_fail_returns_all_empty(self, mock_gen):
        mock_gen.side_effect = RuntimeError("API error")
        chunks = [_make_chunk("a", "x"), _make_chunk("b", "y")]

        result = generate_chunk_contexts("summary", chunks, MagicMock(), "gpt-4")

        assert result == {"a": "", "b": ""}


# ---------------------------------------------------------------------------
# enrich_chunks
# ---------------------------------------------------------------------------


class TestEnrichChunks:
    def test_prepends_context(self):
        chunks = [_make_chunk("c0", "original text")]
        contexts = {"c0": "This chunk discusses revenue."}
        result = enrich_chunks(chunks, contexts)

        assert len(result) == 1
        assert result[0] == "This chunk discusses revenue.\n\noriginal text"

    def test_empty_context_returns_original(self):
        chunks = [_make_chunk("c0", "original")]
        contexts = {"c0": ""}
        result = enrich_chunks(chunks, contexts)
        assert result[0] == "original"

    def test_missing_context_key_returns_original(self):
        chunks = [_make_chunk("c0", "original")]
        contexts = {}
        result = enrich_chunks(chunks, contexts)
        assert result[0] == "original"

    @pytest.mark.parametrize(
        ("ctx", "expected"),
        [
            ("This is context.", "This is context.\n\nchunk text"),
            ("", "chunk text"),
        ],
        ids=["with-context", "empty-context"],
    )
    def test_enrichment_variations(self, ctx: str, expected: str):
        chunks = [_make_chunk("c0", "chunk text")]
        result = enrich_chunks(chunks, {"c0": ctx})
        assert result[0] == expected

    def test_multiple_chunks_order_preserved(self):
        chunks = [
            _make_chunk("a", "text A"),
            _make_chunk("b", "text B"),
            _make_chunk("c", "text C"),
        ]
        contexts = {"a": "ctx A", "b": "", "c": "ctx C"}
        result = enrich_chunks(chunks, contexts)

        assert result[0] == "ctx A\n\ntext A"
        assert result[1] == "text B"
        assert result[2] == "ctx C\n\ntext C"

    def test_returns_list_of_strings(self):
        chunks = [_make_chunk("c0", "text")]
        contexts = {"c0": "context"}
        result = enrich_chunks(chunks, contexts)
        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)
