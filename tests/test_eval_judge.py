"""Tests for LLM-as-Judge answer evaluation metrics.

All Azure OpenAI calls are mocked — no live API calls.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from idp_azure.evaluation.metrics.answer import (
    JudgeConfig,
    check_citation_accuracy,
    detect_abstention,
    judge_completeness,
    judge_faithfulness,
    judge_relevance,
)
from idp_azure.evaluation.models import ClaimVerification, JudgeResult

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_parse_response(parsed_obj):
    """Build a mock completion matching client.beta.chat.completions.parse() shape."""
    message = MagicMock()
    message.parsed = parsed_obj
    message.refusal = None

    choice = MagicMock()
    choice.message = message

    completion = MagicMock()
    completion.choices = [choice]
    return completion


# ---------------------------------------------------------------------------
# JudgeConfig
# ---------------------------------------------------------------------------


class TestJudgeConfig:
    def test_defaults(self):
        cfg = JudgeConfig()

        assert cfg.model == "gpt-4o-mini"
        assert cfg.temperature == 0.0
        assert cfg.max_retries == 2
        assert cfg.azure_endpoint == ""
        assert cfg.api_key == ""
        assert cfg.api_version == "2025-03-01-preview"

    def test_custom_values(self):
        cfg = JudgeConfig(model="gpt-4o", temperature=0.3, max_retries=5)

        assert cfg.model == "gpt-4o"
        assert cfg.temperature == 0.3
        assert cfg.max_retries == 5


# ---------------------------------------------------------------------------
# Faithfulness
# ---------------------------------------------------------------------------


class TestJudgeFaithfulness:
    @patch("idp_azure.evaluation.metrics.answer._create_openai_client")
    def test_response_parsing(self, mock_create_client):
        from idp_azure.evaluation.metrics.answer import FaithfulnessResponse

        parsed = FaithfulnessResponse(
            reasoning="Claim 1 is supported. Claim 2 is supported.",
            claims=[
                ClaimVerification(text="The revenue was $10M", supported=True),
                ClaimVerification(text="Growth was 15%", supported=True),
            ],
            label="FAITHFUL",
            score=1.0,
        )

        client = MagicMock()
        client.beta.chat.completions.parse.return_value = _mock_parse_response(parsed)
        mock_create_client.return_value = client

        result = judge_faithfulness(
            question="What was the revenue?",
            answer="The revenue was $10M with 15% growth.",
            context="Revenue: $10M. Growth rate: 15%.",
        )

        assert isinstance(result, JudgeResult)
        assert result.metric == "faithfulness"
        assert result.label == "FAITHFUL"
        assert result.score == 1.0
        assert len(result.claims) == 2
        assert result.claims[0].text == "The revenue was $10M"
        assert result.claims[0].supported is True

    @patch("idp_azure.evaluation.metrics.answer._create_openai_client")
    def test_parse_failure_returns_zero_score(self, mock_create_client):
        client = MagicMock()
        client.beta.chat.completions.parse.side_effect = Exception("API error")
        mock_create_client.return_value = client

        result = judge_faithfulness(
            question="Q?",
            answer="A.",
            context="C.",
        )

        assert result.score == 0.0
        assert result.label == "UNKNOWN"
        assert "failed" in result.reasoning.lower()


# ---------------------------------------------------------------------------
# Relevance
# ---------------------------------------------------------------------------


class TestJudgeRelevance:
    @patch("idp_azure.evaluation.metrics.answer._create_openai_client")
    def test_response_parsing(self, mock_create_client):
        from idp_azure.evaluation.metrics.answer import RelevanceResponse

        parsed = RelevanceResponse(
            reasoning="The answer directly addresses the question about revenue.",
            label="RELEVANT",
            score=1.0,
        )

        client = MagicMock()
        client.beta.chat.completions.parse.return_value = _mock_parse_response(parsed)
        mock_create_client.return_value = client

        result = judge_relevance(
            question="What was the revenue?",
            answer="The revenue was $10M.",
        )

        assert isinstance(result, JudgeResult)
        assert result.metric == "relevance"
        assert result.label == "RELEVANT"
        assert result.score == 1.0

    @patch("idp_azure.evaluation.metrics.answer._create_openai_client")
    def test_partial_relevance(self, mock_create_client):
        from idp_azure.evaluation.metrics.answer import RelevanceResponse

        parsed = RelevanceResponse(
            reasoning="Partially addresses the question.",
            label="PARTIAL",
            score=0.5,
        )

        client = MagicMock()
        client.beta.chat.completions.parse.return_value = _mock_parse_response(parsed)
        mock_create_client.return_value = client

        result = judge_relevance(question="Q?", answer="A.")

        assert result.label == "PARTIAL"
        assert result.score == 0.5


# ---------------------------------------------------------------------------
# Completeness
# ---------------------------------------------------------------------------


class TestJudgeCompleteness:
    @patch("idp_azure.evaluation.metrics.answer._create_openai_client")
    def test_response_parsing(self, mock_create_client):
        from idp_azure.evaluation.metrics.answer import CompletenessResponse

        parsed = CompletenessResponse(
            reasoning="All key points covered.",
            label="COMPLETE",
            score=1.0,
        )

        client = MagicMock()
        client.beta.chat.completions.parse.return_value = _mock_parse_response(parsed)
        mock_create_client.return_value = client

        result = judge_completeness(
            question="What is the summary?",
            answer="Full summary here.",
            expected_answer="Full summary here.",
        )

        assert isinstance(result, JudgeResult)
        assert result.metric == "completeness"
        assert result.label == "COMPLETE"
        assert result.score == 1.0

    def test_empty_expected_answer_returns_complete(self):
        result = judge_completeness(
            question="What is the summary?",
            answer="Some answer.",
            expected_answer="",
        )

        assert result.label == "COMPLETE"
        assert result.score == 1.0
        assert "empty" in result.reasoning.lower()


# ---------------------------------------------------------------------------
# Abstention Detection
# ---------------------------------------------------------------------------


class TestDetectAbstention:
    @pytest.mark.parametrize(
        "answer",
        [
            "I don't know the answer to that question.",
            "I cannot find any relevant information.",
            "I couldn't find that in the documents.",
            "No relevant information was found.",
            "The answer is not found in the documents.",
            "The documents don't contain this information.",
            "The documents do not contain that data.",
            "Unable to find the requested information.",
            "Unable to answer based on available data.",
            "This cannot be determined from the provided documents.",
            "That topic is not mentioned in the documents.",
        ],
    )
    def test_positive(self, answer):
        assert detect_abstention(answer) is True

    @pytest.mark.parametrize(
        "answer",
        [
            "The revenue was $10 million in 2024.",
            "According to the report, growth was 15%.",
            "The document discusses three main topics.",
            "Here are the key findings from the analysis.",
            "",
        ],
    )
    def test_negative(self, answer):
        assert detect_abstention(answer) is False


# ---------------------------------------------------------------------------
# Citation Accuracy
# ---------------------------------------------------------------------------


class TestCheckCitationAccuracy:
    def test_with_valid_citations(self):
        answer = (
            "Revenue was $10M [report.pdf]. "
            "Growth was 15% (Source: financials.xlsx)."
        )
        result = check_citation_accuracy(
            answer=answer,
            retrieved_content=["revenue content", "growth content"],
            retrieved_doc_ids=["report.pdf", "financials.xlsx"],
        )

        assert result["citations_found"] == 2
        assert result["citations_valid"] == 2
        assert result["accuracy"] == 1.0
        assert result["invalid_citations"] == []

    def test_with_invalid_citations(self):
        answer = "Revenue was $10M [report.pdf]. Growth was 15% [unknown.docx]."
        result = check_citation_accuracy(
            answer=answer,
            retrieved_content=["content"],
            retrieved_doc_ids=["report.pdf"],
        )

        assert result["citations_found"] == 2
        assert result["citations_valid"] == 1
        assert result["accuracy"] == 0.5
        assert "unknown.docx" in result["invalid_citations"]

    def test_no_citations(self):
        answer = "The revenue was $10 million."
        result = check_citation_accuracy(
            answer=answer,
            retrieved_content=["content"],
            retrieved_doc_ids=["report.pdf"],
        )

        assert result["citations_found"] == 0
        assert result["citations_valid"] == 0
        assert result["accuracy"] == 1.0
        assert result["invalid_citations"] == []

    def test_parenthetical_citation_with_page(self):
        answer = "Revenue details (financials.pdf, page 3) show growth."
        result = check_citation_accuracy(
            answer=answer,
            retrieved_content=["content"],
            retrieved_doc_ids=["financials.pdf"],
        )

        assert result["citations_found"] == 1
        assert result["citations_valid"] == 1
        assert result["accuracy"] == 1.0

    def test_case_insensitive_matching(self):
        answer = "Details in [Report.PDF] show the data."
        result = check_citation_accuracy(
            answer=answer,
            retrieved_content=["content"],
            retrieved_doc_ids=["report.pdf"],
        )

        assert result["citations_valid"] == 1
