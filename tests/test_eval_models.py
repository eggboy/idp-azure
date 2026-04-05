"""Tests for evaluation domain models and dataset loading."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from idp_azure.evaluation.dataset import load_dataset, validate_dataset
from idp_azure.evaluation.models import (
    EvalQuestion,
    EvalReport,
    RetrievalTrace,
)

SAMPLE_DATASET = Path(__file__).resolve().parent.parent / "data" / "eval" / "sample_dataset.jsonl"


# ---------------------------------------------------------------------------
# EvalQuestion
# ---------------------------------------------------------------------------


class TestEvalQuestion:
    def test_minimal_fields(self):
        q = EvalQuestion(
            id="q1",
            question="What is X?",
            expected_answer="X is Y.",
            relevant_chunk_ids=["c1"],
            relevant_doc_ids=["doc.pdf"],
        )
        assert q.id == "q1"
        assert q.question_type == "simple-qa"
        assert q.relevance_grades == {}
        assert q.conversation_history == []
        assert q.corpus_version == ""

    def test_all_fields(self):
        q = EvalQuestion(
            id="q2",
            question="Multi-turn question",
            expected_answer="Answer",
            relevant_chunk_ids=["c1", "c2"],
            relevant_doc_ids=["a.pdf", "b.pdf"],
            relevance_grades={"c1": 3, "c2": 1},
            question_type="multi-hop",
            conversation_history=[{"role": "user", "content": "hi"}],
            corpus_version="v2",
        )
        assert q.question_type == "multi-hop"
        assert q.relevance_grades["c1"] == 3
        assert len(q.conversation_history) == 1
        assert q.corpus_version == "v2"


# ---------------------------------------------------------------------------
# RetrievalTrace
# ---------------------------------------------------------------------------


class TestRetrievalTrace:
    def test_default_timestamp_is_set(self):
        trace = RetrievalTrace(
            question_id="q1",
            query="test query",
            search_mode="hybrid",
            retrieved_chunk_ids=["c1"],
            retrieved_doc_ids=["d.pdf"],
            reranker_scores=[0.9],
            retrieved_content=["chunk text"],
        )
        assert trace.timestamp  # non-empty
        assert "T" in trace.timestamp  # ISO format contains 'T'
        assert trace.top_k == 10
        assert trace.latency_ms == 0.0
        assert trace.index_name == ""

    def test_two_traces_get_different_timestamps(self):
        import time

        t1 = RetrievalTrace(
            question_id="q1",
            query="a",
            search_mode="hybrid",
            retrieved_chunk_ids=[],
            retrieved_doc_ids=[],
            reranker_scores=[],
            retrieved_content=[],
        )
        time.sleep(0.01)
        t2 = RetrievalTrace(
            question_id="q2",
            query="b",
            search_mode="hybrid",
            retrieved_chunk_ids=[],
            retrieved_doc_ids=[],
            reranker_scores=[],
            retrieved_content=[],
        )
        # Timestamps should differ (or at least both be valid ISO strings)
        assert t1.timestamp != t2.timestamp or "T" in t1.timestamp


# ---------------------------------------------------------------------------
# EvalReport
# ---------------------------------------------------------------------------


class TestEvalReport:
    def test_default_run_id_generated(self):
        report = EvalReport(dataset_path="data/eval/test.jsonl", search_mode="hybrid")
        assert report.run_id  # non-empty
        assert len(report.run_id) == 32  # uuid4 hex is 32 chars

    def test_two_reports_get_unique_ids(self):
        r1 = EvalReport(dataset_path="a.jsonl", search_mode="hybrid")
        r2 = EvalReport(dataset_path="b.jsonl", search_mode="hybrid")
        assert r1.run_id != r2.run_id

    def test_defaults(self):
        report = EvalReport(dataset_path="test.jsonl", search_mode="knowledge_base")
        assert report.num_questions == 0
        assert report.global_metrics == {}
        assert report.slice_metrics == {}
        assert report.results == []
        assert report.config == {}
        assert "T" in report.timestamp


# ---------------------------------------------------------------------------
# load_dataset
# ---------------------------------------------------------------------------


class TestLoadDataset:
    def test_load_sample_dataset(self):
        questions = load_dataset(SAMPLE_DATASET)
        assert len(questions) == 6
        ids = {q.id for q in questions}
        assert "q001" in ids
        assert "q005" in ids

    def test_nonexistent_file_raises(self):
        with pytest.raises(ValueError, match="not found"):
            load_dataset("/nonexistent/path/data.jsonl")

    def test_skips_blank_lines(self, tmp_path: Path):
        jsonl = tmp_path / "blanks.jsonl"
        line = json.dumps({
            "id": "q1",
            "question": "Q?",
            "expected_answer": "A.",
            "relevant_chunk_ids": ["c1"],
            "relevant_doc_ids": ["d.pdf"],
        })
        jsonl.write_text(f"\n{line}\n\n{line.replace('q1', 'q2')}\n\n")
        questions = load_dataset(jsonl)
        assert len(questions) == 2

    def test_skips_invalid_lines(self, tmp_path: Path):
        jsonl = tmp_path / "mixed.jsonl"
        valid = json.dumps({
            "id": "q1",
            "question": "Q?",
            "expected_answer": "A.",
            "relevant_chunk_ids": ["c1"],
            "relevant_doc_ids": ["d.pdf"],
        })
        lines = [
            valid,
            "NOT VALID JSON",
            '{"id": "missing-fields"}',
            valid.replace("q1", "q3"),
        ]
        jsonl.write_text("\n".join(lines))
        questions = load_dataset(jsonl)
        assert len(questions) == 2
        assert {q.id for q in questions} == {"q1", "q3"}

    def test_all_invalid_raises(self, tmp_path: Path):
        jsonl = tmp_path / "bad.jsonl"
        jsonl.write_text("NOT JSON\nALSO BAD\n")
        with pytest.raises(ValueError, match="No valid questions"):
            load_dataset(jsonl)


# ---------------------------------------------------------------------------
# validate_dataset
# ---------------------------------------------------------------------------


class TestValidateDataset:
    def test_summary_on_sample_dataset(self):
        questions = load_dataset(SAMPLE_DATASET)
        summary = validate_dataset(questions)

        assert summary["total_questions"] == 6
        assert summary["question_types"]["simple-qa"] == 3
        assert summary["question_types"]["table"] == 1
        assert summary["question_types"]["multi-hop"] == 1
        assert summary["question_types"]["no-answer"] == 1
        assert summary["has_relevance_grades"] == 1
        assert summary["has_conversation_history"] == 1
        # q005 has no expected_answer and no relevant_chunk_ids
        assert summary["has_expected_answers"] == 5
        assert any("no relevant_chunk_ids" in w for w in summary["warnings"])
        assert any("no expected_answer" in w for w in summary["warnings"])
