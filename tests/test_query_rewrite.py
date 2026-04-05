"""Tests for query rewrite module."""

from __future__ import annotations

import re
from unittest.mock import MagicMock

import pytest

from idp_azure.search.query_rewrite import (
    QueryRewriteResult,
    _COREFERENCE_PATTERN,
    _SKIP_EXPANSION_PATTERN,
    _needs_rewrite,
    build_search_texts,
    rewrite_query,
)


# ---------------------------------------------------------------------------
# Heuristic detection
# ---------------------------------------------------------------------------


class TestNeedsRewrite:
    def test_single_turn_no_messages(self):
        assert _needs_rewrite("What is revenue?", None) is False

    def test_single_turn_one_message(self):
        msgs = [{"role": "user", "content": "What is revenue?"}]
        assert _needs_rewrite("What is revenue?", msgs) is False

    def test_multi_turn_with_coreference(self):
        msgs = [
            {"role": "user", "content": "Tell me about Division A"},
            {"role": "assistant", "content": "Division A had $4.2B revenue..."},
            {"role": "user", "content": "What about the other one?"},
        ]
        assert _needs_rewrite("What about the other one?", msgs) is True

    def test_multi_turn_pronoun_it(self):
        msgs = [
            {"role": "user", "content": "What is the API rate limit?"},
            {"role": "assistant", "content": "The rate limit is 100 req/s."},
            {"role": "user", "content": "Can it be increased?"},
        ]
        assert _needs_rewrite("Can it be increased?", msgs) is True

    def test_multi_turn_short_followup(self):
        msgs = [
            {"role": "user", "content": "Revenue breakdown by region"},
            {"role": "assistant", "content": "APAC: $1.2B, EMEA: $0.8B..."},
            {"role": "user", "content": "And margins?"},
        ]
        assert _needs_rewrite("And margins?", msgs) is True

    def test_multi_turn_standalone_query(self):
        msgs = [
            {"role": "user", "content": "Tell me about Division A"},
            {"role": "assistant", "content": "Division A had $4.2B..."},
            {"role": "user", "content": "What is the total revenue for 2024?"},
        ]
        assert _needs_rewrite("What is the total revenue for 2024?", msgs) is False

    def test_elaborate_keyword(self):
        msgs = [
            {"role": "user", "content": "What is the architecture?"},
            {"role": "assistant", "content": "The system uses microservices..."},
            {"role": "user", "content": "elaborate"},
        ]
        assert _needs_rewrite("elaborate", msgs) is True


class TestCoreferencePattern:
    @pytest.mark.parametrize(
        "text",
        [
            "What about it?",
            "Tell me more about them",
            "How does that compare?",
            "What about the other one?",
            "show me more details",
            "continue",
            "elaborate on this",
        ],
    )
    def test_detects_coreferences(self, text: str):
        assert _COREFERENCE_PATTERN.search(text) is not None

    @pytest.mark.parametrize(
        "text",
        [
            "What is the revenue for Division A in Q3?",
            "List all financial metrics for 2024",
            "Compare APAC and EMEA performance",
        ],
    )
    def test_no_false_positives_on_standalone(self, text: str):
        assert _COREFERENCE_PATTERN.search(text) is None


class TestSkipExpansionPattern:
    @pytest.mark.parametrize(
        "text",
        [
            'search for "exact phrase" in docs',
            "invoice 84721 details",
            "IFRS compliance requirements",
            "report.pdf page 3",
        ],
    )
    def test_detects_precise_queries(self, text: str):
        assert _SKIP_EXPANSION_PATTERN.search(text) is not None

    def test_allows_normal_queries(self):
        assert _SKIP_EXPANSION_PATTERN.search("What are the financial results?") is None


# ---------------------------------------------------------------------------
# QueryRewriteResult and build_search_texts
# ---------------------------------------------------------------------------


class TestBuildSearchTexts:
    def test_no_expansions(self):
        result = QueryRewriteResult(
            rewritten_query="What is Division B revenue?",
            keyword_expansions=[],
            rewrite_applied=True,
        )
        bm25, semantic = build_search_texts(result)
        assert bm25 == "What is Division B revenue?"
        assert semantic == "What is Division B revenue?"

    def test_with_expansions(self):
        result = QueryRewriteResult(
            rewritten_query="What is the staff headcount?",
            keyword_expansions=["FTE count", "employee count"],
            rewrite_applied=True,
        )
        bm25, semantic = build_search_texts(result)
        assert "FTE count" in bm25
        assert "employee count" in bm25
        assert "staff headcount" in bm25
        # Semantic text should be clean
        assert semantic == "What is the staff headcount?"
        assert "FTE" not in semantic

    def test_passthrough(self):
        result = QueryRewriteResult(
            rewritten_query="What is revenue?",
            keyword_expansions=[],
            rewrite_applied=False,
        )
        bm25, semantic = build_search_texts(result)
        assert bm25 == "What is revenue?"
        assert semantic == "What is revenue?"


# ---------------------------------------------------------------------------
# rewrite_query
# ---------------------------------------------------------------------------


def _make_mock_client(response_json: str) -> MagicMock:
    client = MagicMock()
    choice = MagicMock()
    choice.message.content = response_json
    result = MagicMock()
    result.choices = [choice]
    client.chat.completions.create.return_value = result
    return client


class TestRewriteQuery:
    def test_skips_rewrite_for_standalone_query(self):
        client = MagicMock()
        result = rewrite_query("What is the revenue?", client, "gpt-5-mini")
        assert result.rewritten_query == "What is the revenue?"
        assert result.rewrite_applied is False
        # LLM should NOT have been called
        client.chat.completions.create.assert_not_called()

    def test_calls_llm_for_coreference(self):
        response = QueryRewriteResult(
            rewritten_query="What is the revenue for Division B in Q3?",
            keyword_expansions=[],
            rewrite_applied=True,
        )
        client = _make_mock_client(response.model_dump_json())
        messages = [
            {"role": "user", "content": "Tell me about Division B"},
            {"role": "assistant", "content": "Division B operates in EMEA..."},
            {"role": "user", "content": "What about its revenue?"},
        ]

        result = rewrite_query(
            "What about its revenue?", client, "gpt-5-mini", messages=messages
        )
        assert result.rewrite_applied is True
        assert "Division B" in result.rewritten_query
        client.chat.completions.create.assert_called_once()

    def test_deduplicates_expansions(self):
        response = QueryRewriteResult(
            rewritten_query="What is the staff headcount?",
            keyword_expansions=["staff headcount", "FTE count"],
            rewrite_applied=True,
        )
        client = _make_mock_client(response.model_dump_json())
        messages = [
            {"role": "user", "content": "about employees"},
            {"role": "assistant", "content": "we have info..."},
            {"role": "user", "content": "how many are there?"},
        ]

        result = rewrite_query(
            "how many are there?", client, "gpt-5-mini", messages=messages
        )
        # "staff headcount" is already in the rewritten query, should be deduped
        assert "staff headcount" not in result.keyword_expansions
        assert "FTE count" in result.keyword_expansions

    def test_fallback_on_parse_error(self):
        client = _make_mock_client("not valid json")
        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "response"},
            {"role": "user", "content": "tell me more about it"},
        ]

        result = rewrite_query(
            "tell me more about it", client, "gpt-5-mini", messages=messages
        )
        assert result.rewritten_query == "tell me more about it"
        assert result.rewrite_applied is False

    def test_llm_error_propagates(self):
        """LLM errors propagate — the caller (QueryService) handles fallback."""
        client = MagicMock()
        client.chat.completions.create.side_effect = RuntimeError("API error")
        messages = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "response"},
            {"role": "user", "content": "what about it?"},
        ]

        with pytest.raises(RuntimeError, match="API error"):
            rewrite_query(
                "what about it?", client, "gpt-5-mini", messages=messages
            )

    def test_system_prompt_includes_rules(self):
        response = QueryRewriteResult(
            rewritten_query="standalone query",
            keyword_expansions=[],
            rewrite_applied=True,
        )
        client = _make_mock_client(response.model_dump_json())
        messages = [
            {"role": "user", "content": "about the thing"},
            {"role": "assistant", "content": "info"},
            {"role": "user", "content": "what about it?"},
        ]

        rewrite_query("what about it?", client, "gpt-5-mini", messages=messages)

        call_args = client.chat.completions.create.call_args
        system_msg = call_args.kwargs["messages"][0]["content"]
        assert "standalone" in system_msg.lower()
        assert "data" in system_msg.lower()  # injection guard

    def test_precise_query_suppresses_expansions(self):
        response = QueryRewriteResult(
            rewritten_query='What are IFRS compliance requirements for invoice 84721?',
            keyword_expansions=[],
            rewrite_applied=True,
        )
        client = _make_mock_client(response.model_dump_json())
        messages = [
            {"role": "user", "content": "look at invoice 84721"},
            {"role": "assistant", "content": "found it"},
            {"role": "user", "content": "what about its IFRS compliance?"},
        ]

        rewrite_query(
            "what about its IFRS compliance?", client, "gpt-5-mini", messages=messages
        )

        call_args = client.chat.completions.create.call_args
        user_msg = call_args.kwargs["messages"][1]["content"]
        assert "Do NOT generate keyword expansions" in user_msg
