"""LLM-as-Judge answer evaluation metrics.

Provides faithfulness, relevance, and completeness judges using structured
output from Azure OpenAI, plus code-based abstention detection and citation
accuracy checks.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass
from typing import Any

import openai
from pydantic import BaseModel, Field

from idp_azure.evaluation.models import ClaimVerification, JudgeResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class JudgeConfig:
    """Configuration for LLM-as-Judge evaluation."""

    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_retries: int = 2
    azure_endpoint: str = ""
    api_key: str = ""
    api_version: str = "2025-03-01-preview"


# ---------------------------------------------------------------------------
# Prompt Templates (versioned)
# ---------------------------------------------------------------------------

FAITHFULNESS_PROMPT_V1 = """\
You are an expert evaluator assessing whether an answer is faithful to the provided context.

TASK: Extract atomic factual claims from the answer, then verify each claim against the context.

DEFINITIONS:
- A "claim" is a single factual statement that can be verified independently.
- A claim is "supported" if the context contains information that directly supports or implies it.
- A claim is "not supported" if the context does not contain relevant information, \
OR if the context contradicts it.
- Paraphrasing is acceptable — the claim doesn't need to use the exact same words.

EDGE CASES:
- Generic statements like "The document discusses..." are always supported if the context exists.
- Numerical values must match exactly (or be correctly rounded).
- If the answer says "I don't know" or declines to answer, it is FAITHFUL (no unsupported claims).

Analyze step by step, then provide your verdict."""

RELEVANCE_PROMPT_V1 = """\
You are an expert evaluator assessing whether an answer addresses the user's question.

TASK: Determine if the answer is relevant to the question asked.

DEFINITIONS:
- RELEVANT: The answer directly and fully addresses the question asked.
- PARTIAL: The answer addresses some aspects of the question but misses key parts, \
or answers a related but different question.
- IRRELEVANT: The answer does not address the question at all, \
or provides completely off-topic information.

EDGE CASES:
- An answer that correctly says "I don't know" or "The documents don't contain this information" \
IS relevant (it addresses the question honestly).
- A technically correct answer to a different question is IRRELEVANT.

Analyze step by step, then provide your verdict."""

COMPLETENESS_PROMPT_V1 = """\
You are an expert evaluator assessing whether an answer completely covers the expected information.

TASK: Compare the generated answer against the expected answer to assess completeness.

DEFINITIONS:
- COMPLETE: The answer covers all key points from the expected answer. \
Minor wording differences are acceptable.
- PARTIAL: The answer covers some key points but misses important information \
present in the expected answer.
- INCOMPLETE: The answer misses most or all key points from the expected answer.

EDGE CASES:
- The answer may include additional correct information not in the expected answer — \
this does NOT reduce the score.
- If the expected answer is empty, return COMPLETE.

Analyze step by step, then provide your verdict."""

# ---------------------------------------------------------------------------
# Structured Response Models (internal — used as response_format only)
# ---------------------------------------------------------------------------


class FaithfulnessResponse(BaseModel):
    """Structured output schema for faithfulness evaluation."""

    reasoning: str = Field(description="Step-by-step analysis of each claim against the context")
    claims: list[ClaimVerification] = Field(description="Each atomic claim and whether it is supported")
    label: str = Field(description="FAITHFUL or NOT_FAITHFUL")
    score: float = Field(description="Fraction of supported claims (0.0 to 1.0)")


class RelevanceResponse(BaseModel):
    """Structured output schema for relevance evaluation."""

    reasoning: str = Field(description="Analysis of how the answer relates to the question")
    label: str = Field(description="RELEVANT, PARTIAL, or IRRELEVANT")
    score: float = Field(description="1.0 for RELEVANT, 0.5 for PARTIAL, 0.0 for IRRELEVANT")


class CompletenessResponse(BaseModel):
    """Structured output schema for completeness evaluation."""

    reasoning: str = Field(description="Analysis comparing answer coverage to expected answer")
    label: str = Field(description="COMPLETE, PARTIAL, or INCOMPLETE")
    score: float = Field(description="1.0 for COMPLETE, 0.5 for PARTIAL, 0.0 for INCOMPLETE")


# ---------------------------------------------------------------------------
# Client Factory
# ---------------------------------------------------------------------------


def _create_openai_client(config: JudgeConfig) -> openai.AzureOpenAI:
    """Create Azure OpenAI client for judge calls."""
    endpoint = config.azure_endpoint or os.environ["AZURE_OPENAI_ENDPOINT"]
    api_key = config.api_key or os.environ["AZURE_OPENAI_API_KEY"]
    return openai.AzureOpenAI(
        azure_endpoint=endpoint,
        api_key=api_key,
        api_version=config.api_version,
        max_retries=config.max_retries,
    )


# ---------------------------------------------------------------------------
# Label Extraction Fallback
# ---------------------------------------------------------------------------

_LABEL_PATTERNS: dict[str, re.Pattern[str]] = {
    "faithfulness": re.compile(r"\b(FAITHFUL|NOT_FAITHFUL)\b"),
    "relevance": re.compile(r"\b(RELEVANT|PARTIAL|IRRELEVANT)\b"),
    "completeness": re.compile(r"\b(COMPLETE|PARTIAL|INCOMPLETE)\b"),
}


def _extract_label_fallback(text: str, metric: str) -> str:
    """Try to extract a label from raw text when structured parsing fails."""
    pattern = _LABEL_PATTERNS.get(metric)
    if pattern:
        match = pattern.search(text)
        if match:
            return match.group(1)
    return "UNKNOWN"


# ---------------------------------------------------------------------------
# Judge Functions
# ---------------------------------------------------------------------------


def judge_faithfulness(
    question: str,
    answer: str,
    context: str,
    config: JudgeConfig | None = None,
) -> JudgeResult:
    """Judge answer faithfulness using claim extraction and verification."""
    config = config or JudgeConfig()
    client = _create_openai_client(config)

    try:
        completion = client.beta.chat.completions.parse(
            model=config.model,
            temperature=config.temperature,
            messages=[
                {"role": "system", "content": FAITHFULNESS_PROMPT_V1},
                {
                    "role": "user",
                    "content": (
                        f"QUESTION:\n{question}\n\n"
                        f"CONTEXT:\n{context}\n\n"
                        f"ANSWER:\n{answer}"
                    ),
                },
            ],
            response_format=FaithfulnessResponse,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            refusal = completion.choices[0].message.refusal or "No parsed response returned"
            logger.warning("Faithfulness judge returned no parsed output: %s", refusal)
            return JudgeResult(metric="faithfulness", label="UNKNOWN", score=0.0, reasoning=refusal)

        return JudgeResult(
            metric="faithfulness",
            label=parsed.label,
            score=parsed.score,
            reasoning=parsed.reasoning,
            claims=parsed.claims,
        )
    except Exception:
        logger.warning("Faithfulness judge parse failed", exc_info=True)
        return JudgeResult(
            metric="faithfulness",
            label="UNKNOWN",
            score=0.0,
            reasoning="LLM judge call failed — see logs for details",
        )


def judge_relevance(
    question: str,
    answer: str,
    config: JudgeConfig | None = None,
) -> JudgeResult:
    """Judge answer relevance to the question."""
    config = config or JudgeConfig()
    client = _create_openai_client(config)

    try:
        completion = client.beta.chat.completions.parse(
            model=config.model,
            temperature=config.temperature,
            messages=[
                {"role": "system", "content": RELEVANCE_PROMPT_V1},
                {
                    "role": "user",
                    "content": f"QUESTION:\n{question}\n\nANSWER:\n{answer}",
                },
            ],
            response_format=RelevanceResponse,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            refusal = completion.choices[0].message.refusal or "No parsed response returned"
            logger.warning("Relevance judge returned no parsed output: %s", refusal)
            return JudgeResult(metric="relevance", label="UNKNOWN", score=0.0, reasoning=refusal)

        return JudgeResult(
            metric="relevance",
            label=parsed.label,
            score=parsed.score,
            reasoning=parsed.reasoning,
        )
    except Exception:
        logger.warning("Relevance judge parse failed", exc_info=True)
        return JudgeResult(
            metric="relevance",
            label="UNKNOWN",
            score=0.0,
            reasoning="LLM judge call failed — see logs for details",
        )


def judge_completeness(
    question: str,
    answer: str,
    expected_answer: str,
    config: JudgeConfig | None = None,
) -> JudgeResult:
    """Judge answer completeness against expected answer."""
    config = config or JudgeConfig()

    if not expected_answer.strip():
        return JudgeResult(
            metric="completeness",
            label="COMPLETE",
            score=1.0,
            reasoning="Expected answer is empty — marking as COMPLETE per evaluation rules.",
        )

    client = _create_openai_client(config)

    try:
        completion = client.beta.chat.completions.parse(
            model=config.model,
            temperature=config.temperature,
            messages=[
                {"role": "system", "content": COMPLETENESS_PROMPT_V1},
                {
                    "role": "user",
                    "content": (
                        f"QUESTION:\n{question}\n\n"
                        f"EXPECTED ANSWER:\n{expected_answer}\n\n"
                        f"GENERATED ANSWER:\n{answer}"
                    ),
                },
            ],
            response_format=CompletenessResponse,
        )
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            refusal = completion.choices[0].message.refusal or "No parsed response returned"
            logger.warning("Completeness judge returned no parsed output: %s", refusal)
            return JudgeResult(metric="completeness", label="UNKNOWN", score=0.0, reasoning=refusal)

        return JudgeResult(
            metric="completeness",
            label=parsed.label,
            score=parsed.score,
            reasoning=parsed.reasoning,
        )
    except Exception:
        logger.warning("Completeness judge parse failed", exc_info=True)
        return JudgeResult(
            metric="completeness",
            label="UNKNOWN",
            score=0.0,
            reasoning="LLM judge call failed — see logs for details",
        )


# ---------------------------------------------------------------------------
# Embedding-Based Answer Correctness
# ---------------------------------------------------------------------------


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(x * x for x in b))
    if mag_a == 0.0 or mag_b == 0.0:
        return 0.0
    return dot / (mag_a * mag_b)


def compute_answer_correctness(
    answer: str,
    expected_answer: str,
    client: openai.AzureOpenAI | None = None,
    config: JudgeConfig | None = None,
) -> float:
    """Compute semantic similarity between answer and expected answer using embeddings.

    Returns float 0.0 to 1.0.
    """
    config = config or JudgeConfig()
    if client is None:
        client = _create_openai_client(config)

    response = client.embeddings.create(
        model="text-embedding-3-large",
        input=[answer, expected_answer],
    )
    emb_answer = response.data[0].embedding
    emb_expected = response.data[1].embedding
    return _cosine_similarity(emb_answer, emb_expected)


# ---------------------------------------------------------------------------
# Code-Based Checks
# ---------------------------------------------------------------------------

_ABSTENTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(pattern, re.IGNORECASE)
    for pattern in [
        r"I don'?t know",
        r"I cannot find",
        r"I could not find",
        r"I couldn'?t find",
        r"no relevant information",
        r"not found in the documents?",
        r"the documents? don'?t contain",
        r"the documents? do not contain",
        r"no information (is )?available",
        r"unable to (find|answer|determine)",
        r"does not contain (enough )?information",
        r"there is no information",
        r"cannot be determined from",
        r"not mentioned in",
        r"no data (is )?(available|found)",
    ]
]


def detect_abstention(answer: str) -> bool:
    """Detect if the answer is an abstention (system says 'I don't know')."""
    return any(pattern.search(answer) for pattern in _ABSTENTION_PATTERNS)


_CITATION_PATTERN = re.compile(
    r"""
    Source:\s*([^\n,\]\)]+\.\w{2,5})  # Source: filename.ext  (free-standing or inside parens)
    | \[([^\]]+\.\w{2,5})\]           # [filename.ext]
    | \(([^)]+\.\w{2,5})              # (filename.ext  or  (filename.ext, page X)
        (?:,\s*page\s*\d+)?\)
    """,
    re.VERBOSE | re.IGNORECASE,
)


def check_citation_accuracy(
    answer: str,
    retrieved_content: list[str],
    retrieved_doc_ids: list[str],
) -> dict[str, Any]:
    """Check if citations in the answer match retrieved content.

    Returns dict with citations_found, citations_valid, accuracy, and invalid_citations.
    """
    matches = _CITATION_PATTERN.findall(answer)

    cited_sources: list[str] = []
    for groups in matches:
        source = next((g.strip() for g in groups if g.strip()), None)
        if source:
            # Strip "Source:" prefix if captured inside parenthetical match
            source = re.sub(r"^Source:\s*", "", source, flags=re.IGNORECASE)
            cited_sources.append(source)

    if not cited_sources:
        return {
            "citations_found": 0,
            "citations_valid": 0,
            "accuracy": 1.0,
            "invalid_citations": [],
        }

    doc_id_lower = {doc_id.lower() for doc_id in retrieved_doc_ids}
    valid = 0
    invalid: list[str] = []
    for source in cited_sources:
        if source.lower() in doc_id_lower:
            valid += 1
        else:
            invalid.append(source)

    return {
        "citations_found": len(cited_sources),
        "citations_valid": valid,
        "accuracy": valid / len(cited_sources) if cited_sources else 0.0,
        "invalid_citations": invalid,
    }
