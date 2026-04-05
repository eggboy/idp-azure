"""Domain models for RAG evaluation — questions, traces, judgments, and reports."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------


class EvalQuestion(BaseModel):
    """A single evaluation question from the dataset."""

    id: str
    question: str
    expected_answer: str
    relevant_chunk_ids: list[str]
    relevant_doc_ids: list[str]
    relevance_grades: dict[str, int] = Field(default_factory=dict)
    question_type: str = "simple-qa"
    conversation_history: list[dict] = Field(default_factory=list)
    corpus_version: str = ""


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------


def _utc_iso_now() -> str:
    return datetime.now(UTC).isoformat()


class RetrievalTrace(BaseModel):
    """Captures everything about a retrieval operation for reproducibility."""

    question_id: str
    query: str
    search_mode: str
    retrieved_chunk_ids: list[str]
    retrieved_doc_ids: list[str]
    reranker_scores: list[float | None]
    retrieved_content: list[str]
    latency_ms: float = 0.0
    top_k: int = 10
    index_name: str = ""
    timestamp: str = Field(default_factory=_utc_iso_now)


# ---------------------------------------------------------------------------
# Judgments
# ---------------------------------------------------------------------------


class ClaimVerification(BaseModel):
    """A single claim extracted from an answer."""

    text: str
    supported: bool


class JudgeResult(BaseModel):
    """Result from a single LLM-as-Judge evaluation."""

    metric: str
    label: str
    score: float
    reasoning: str
    claims: list[ClaimVerification] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Results & Reports
# ---------------------------------------------------------------------------


class EvalResult(BaseModel):
    """Per-question evaluation result."""

    question_id: str
    question: str
    question_type: str
    generated_answer: str = ""
    trace: RetrievalTrace | None = None
    retrieval_metrics: dict[str, float] = Field(default_factory=dict)
    judge_results: list[JudgeResult] = Field(default_factory=list)
    answer_correctness: float | None = None


def _uuid_hex() -> str:
    return uuid4().hex


class EvalReport(BaseModel):
    """Aggregate evaluation report for a full eval run."""

    run_id: str = Field(default_factory=_uuid_hex)
    timestamp: str = Field(default_factory=_utc_iso_now)
    dataset_path: str
    search_mode: str
    num_questions: int = 0
    global_metrics: dict[str, float] = Field(default_factory=dict)
    slice_metrics: dict[str, dict[str, float]] = Field(default_factory=dict)
    results: list[EvalResult] = Field(default_factory=list)
    config: dict = Field(default_factory=dict)
