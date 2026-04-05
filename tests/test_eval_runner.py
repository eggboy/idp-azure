"""Tests for the evaluation runner and reporters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from idp_azure.evaluation.models import EvalReport, EvalResult, JudgeResult
from idp_azure.evaluation.reporters.console_reporter import print_report
from idp_azure.evaluation.reporters.json_reporter import generate_json_report, save_json_report
from idp_azure.evaluation.runner import EvalRunConfig

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_DATASET = Path(__file__).resolve().parent.parent / "data" / "eval" / "sample_dataset.jsonl"


@pytest.fixture
def sample_report() -> EvalReport:
    return EvalReport(
        dataset_path="test.jsonl",
        search_mode="hybrid",
        num_questions=2,
        global_metrics={"precision@10": 0.7, "recall@10": 0.8, "ndcg@10": 0.75, "mrr": 0.9},
        slice_metrics={"simple-qa": {"precision@10": 0.8}, "table": {"precision@10": 0.5}},
        results=[
            EvalResult(
                question_id="q1",
                question="What is revenue?",
                question_type="simple-qa",
                retrieval_metrics={"ndcg@10": 0.85},
                judge_results=[JudgeResult(metric="faithfulness", label="FAITHFUL", score=0.9, reasoning="ok")],
            ),
            EvalResult(
                question_id="q2",
                question="Show table data",
                question_type="table",
                retrieval_metrics={"ndcg@10": 0.45},
                judge_results=[JudgeResult(metric="faithfulness", label="NOT_FAITHFUL", score=0.2, reasoning="bad")],
            ),
        ],
    )


# ---------------------------------------------------------------------------
# EvalRunConfig
# ---------------------------------------------------------------------------


class TestEvalRunConfigDefaults:
    def test_defaults(self):
        cfg = EvalRunConfig(dataset_path="data.jsonl")
        assert cfg.dataset_path == "data.jsonl"
        assert cfg.search_mode == "hybrid"
        assert cfg.top_k == 10
        assert cfg.run_retrieval is True
        assert cfg.run_judges is True
        assert cfg.run_correctness is True
        assert cfg.judge_config is None
        assert cfg.output_path is None


# ---------------------------------------------------------------------------
# Runner -- no retrieval, no judges
# ---------------------------------------------------------------------------


class TestRunEvaluationNoRetrievalNoJudges:
    def test_produces_report_with_correct_structure(self):
        """With retrieval and judges disabled the runner should still load the
        dataset and return a well-formed :class:`EvalReport`."""
        from idp_azure.evaluation.runner import run_evaluation

        config = EvalRunConfig(
            dataset_path=str(SAMPLE_DATASET),
            run_retrieval=False,
            run_judges=False,
            run_correctness=False,
        )
        report = run_evaluation(config)

        assert isinstance(report, EvalReport)
        assert report.dataset_path == str(SAMPLE_DATASET)
        assert report.search_mode == "hybrid"
        assert report.num_questions == 6
        assert len(report.results) == 6
        # No retrieval → no retrieval metrics
        assert report.global_metrics == {}
        assert report.slice_metrics == {}
        # Each result should have the question info but empty metrics
        for r in report.results:
            assert r.question_id
            assert r.question
            assert r.generated_answer == ""
            assert r.trace is None
            assert r.retrieval_metrics == {}
            assert r.judge_results == []
            assert r.answer_correctness is None


# ---------------------------------------------------------------------------
# JSON Reporter
# ---------------------------------------------------------------------------


class TestJsonReporter:
    def test_generates_valid_json(self, sample_report: EvalReport):
        raw = generate_json_report(sample_report)
        data = json.loads(raw)
        assert data["dataset_path"] == "test.jsonl"
        assert data["search_mode"] == "hybrid"
        assert data["num_questions"] == 2
        assert len(data["results"]) == 2
        assert "precision@10" in data["global_metrics"]
        assert data["global_metrics"]["precision@10"] == pytest.approx(0.7)

    def test_saves_file(self, sample_report: EvalReport, tmp_path: Path):
        out = tmp_path / "sub" / "report.json"
        result_path = save_json_report(sample_report, out)
        assert result_path == out
        assert out.exists()

        data = json.loads(out.read_text(encoding="utf-8"))
        assert data["search_mode"] == "hybrid"
        assert len(data["results"]) == 2


# ---------------------------------------------------------------------------
# Console Reporter
# ---------------------------------------------------------------------------


class TestConsoleReporter:
    def test_no_crash(self, sample_report: EvalReport, capsys: pytest.CaptureFixture[str]):
        print_report(sample_report)
        captured = capsys.readouterr()
        assert "Evaluation Report" in captured.out
        assert "test.jsonl" in captured.out
        assert "hybrid" in captured.out
        assert "precision@10" in captured.out
        assert "simple-qa" in captured.out

    def test_empty_report(self, capsys: pytest.CaptureFixture[str]):
        report = EvalReport(dataset_path="empty.jsonl", search_mode="hybrid")
        print_report(report)
        captured = capsys.readouterr()
        assert "No results" in captured.out
        assert "Evaluation Report" in captured.out
