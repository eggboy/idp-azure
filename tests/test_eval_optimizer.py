"""Tests for the optimization feedback loop: compare, sweep, regression gate."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from idp_azure.evaluation.compare import (
    check_thresholds,
    compare_reports,
    load_report,
    print_comparison,
    print_threshold_result,
)
from idp_azure.evaluation.models import EvalReport
from idp_azure.evaluation.sweep import SweepResult, _generate_param_combinations, print_sweep_results

if TYPE_CHECKING:
    from pathlib import Path


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def baseline_report() -> EvalReport:
    return EvalReport(
        dataset_path="test.jsonl",
        search_mode="hybrid",
        num_questions=10,
        global_metrics={
            "precision@10": 0.700,
            "recall@10": 0.850,
            "ndcg@10": 0.780,
            "mrr": 0.900,
            "faithfulness": 0.750,
        },
        slice_metrics={
            "simple-qa": {"precision@10": 0.800, "ndcg@10": 0.850},
            "table": {"precision@10": 0.500, "ndcg@10": 0.600},
        },
    )


@pytest.fixture
def experiment_report() -> EvalReport:
    return EvalReport(
        dataset_path="test.jsonl",
        search_mode="hybrid",
        num_questions=10,
        global_metrics={
            "precision@10": 0.750,
            "recall@10": 0.820,
            "ndcg@10": 0.810,
            "mrr": 0.900,
            "faithfulness": 0.800,
        },
        slice_metrics={
            "simple-qa": {"precision@10": 0.850, "ndcg@10": 0.880},
            "table": {"precision@10": 0.600, "ndcg@10": 0.700},
        },
    )


# ---------------------------------------------------------------------------
# compare_reports — global metrics
# ---------------------------------------------------------------------------


class TestCompareReportsGlobal:
    def test_global_deltas_computed(self, baseline_report: EvalReport, experiment_report: EvalReport):
        result = compare_reports(baseline_report, experiment_report)

        delta_map = {d.metric: d for d in result.global_deltas}
        assert len(delta_map) == 5

        # precision@10: 0.700 → 0.750 = +0.050
        p = delta_map["precision@10"]
        assert p.delta == pytest.approx(0.050)
        assert p.pct_change == pytest.approx(7.142857, rel=1e-3)
        assert p.improved is True

        # recall@10: 0.850 → 0.820 = -0.030 (regression)
        r = delta_map["recall@10"]
        assert r.delta == pytest.approx(-0.030)
        assert r.improved is False

        # ndcg@10: 0.780 → 0.810 = +0.030
        n = delta_map["ndcg@10"]
        assert n.delta == pytest.approx(0.030)
        assert n.improved is True

    def test_improvements_and_regressions_classified(
        self, baseline_report: EvalReport, experiment_report: EvalReport
    ):
        result = compare_reports(baseline_report, experiment_report)

        improvement_metrics = {d.metric for d in result.improvements}
        regression_metrics = {d.metric for d in result.regressions}

        assert "precision@10" in improvement_metrics
        assert "ndcg@10" in improvement_metrics
        assert "faithfulness" in improvement_metrics
        assert "recall@10" in regression_metrics

        # mrr unchanged — should not appear in either
        assert "mrr" not in improvement_metrics
        assert "mrr" not in regression_metrics


# ---------------------------------------------------------------------------
# compare_reports — slice metrics
# ---------------------------------------------------------------------------


class TestCompareReportsSlice:
    def test_slice_deltas_computed(self, baseline_report: EvalReport, experiment_report: EvalReport):
        result = compare_reports(baseline_report, experiment_report)

        assert "simple-qa" in result.slice_deltas
        assert "table" in result.slice_deltas

        table_deltas = {d.metric: d for d in result.slice_deltas["table"]}
        # table precision@10: 0.500 → 0.600 = +0.100
        tp = table_deltas["precision@10"]
        assert tp.delta == pytest.approx(0.100)
        assert tp.pct_change == pytest.approx(20.0)
        assert tp.improved is True

        # table ndcg@10: 0.600 → 0.700 = +0.100
        tn = table_deltas["ndcg@10"]
        assert tn.delta == pytest.approx(0.100)
        assert tn.improved is True


# ---------------------------------------------------------------------------
# compare_reports — unchanged metric
# ---------------------------------------------------------------------------


class TestCompareReportsUnchanged:
    def test_unchanged_metric_not_in_regressions_or_improvements(
        self, baseline_report: EvalReport, experiment_report: EvalReport
    ):
        result = compare_reports(baseline_report, experiment_report)

        delta_map = {d.metric: d for d in result.global_deltas}
        mrr = delta_map["mrr"]
        assert mrr.delta == pytest.approx(0.0)

        regression_metrics = {d.metric for d in result.regressions}
        improvement_metrics = {d.metric for d in result.improvements}
        assert "mrr" not in regression_metrics
        assert "mrr" not in improvement_metrics


# ---------------------------------------------------------------------------
# print_comparison
# ---------------------------------------------------------------------------


class TestPrintComparison:
    def test_no_crash(self, capsys, baseline_report: EvalReport, experiment_report: EvalReport):
        result = compare_reports(baseline_report, experiment_report)
        print_comparison(result)
        captured = capsys.readouterr()
        assert "Report Comparison" in captured.out
        assert "Global Metrics" in captured.out
        assert "Summary" in captured.out
        assert baseline_report.run_id[:8] in captured.out


# ---------------------------------------------------------------------------
# check_thresholds — all pass
# ---------------------------------------------------------------------------


class TestCheckThresholdsAllPass:
    def test_all_above_thresholds(self, baseline_report: EvalReport):
        thresholds = {"ndcg@10": 0.5, "precision@10": 0.5}
        result = check_thresholds(baseline_report, thresholds)
        assert result.passed is True
        assert result.failures == []


# ---------------------------------------------------------------------------
# check_thresholds — with failure
# ---------------------------------------------------------------------------


class TestCheckThresholdsWithFailure:
    def test_one_metric_below_threshold(self, baseline_report: EvalReport):
        thresholds = {"ndcg@10": 0.5, "faithfulness": 0.9}
        result = check_thresholds(baseline_report, thresholds)
        assert result.passed is False
        assert len(result.failures) == 1
        f = result.failures[0]
        assert f["metric"] == "faithfulness"
        assert f["threshold"] == 0.9
        assert f["actual"] == pytest.approx(0.750)
        assert f["shortfall"] == pytest.approx(-0.150)


# ---------------------------------------------------------------------------
# check_thresholds — with warning
# ---------------------------------------------------------------------------


class TestCheckThresholdsWithWarning:
    def test_metric_within_10pct_of_threshold(self, baseline_report: EvalReport):
        # precision@10 = 0.700, threshold = 0.650
        # 0.650 * 1.1 = 0.715 > 0.700, so within 10% → warning
        thresholds = {"precision@10": 0.650}
        result = check_thresholds(baseline_report, thresholds)
        assert result.passed is True
        assert len(result.warnings) == 1
        w = result.warnings[0]
        assert w["metric"] == "precision@10"
        assert w["threshold"] == 0.650
        assert w["actual"] == pytest.approx(0.700)


# ---------------------------------------------------------------------------
# check_thresholds — missing metric
# ---------------------------------------------------------------------------


class TestCheckThresholdsMissingMetric:
    def test_missing_metric_treated_as_failure(self, baseline_report: EvalReport):
        thresholds = {"nonexistent_metric": 0.5}
        result = check_thresholds(baseline_report, thresholds)
        assert result.passed is False
        assert len(result.failures) == 1
        f = result.failures[0]
        assert f["metric"] == "nonexistent_metric"
        assert f["actual"] == 0.0


# ---------------------------------------------------------------------------
# print_threshold_result
# ---------------------------------------------------------------------------


class TestPrintThresholdResult:
    def test_no_crash(self, capsys, baseline_report: EvalReport):
        thresholds = {"ndcg@10": 0.5, "faithfulness": 0.9}
        result = check_thresholds(baseline_report, thresholds)
        print_threshold_result(result)
        captured = capsys.readouterr()
        assert "Regression Gate" in captured.out
        assert "RESULT:" in captured.out


# ---------------------------------------------------------------------------
# _generate_param_combinations
# ---------------------------------------------------------------------------


class TestGenerateParamCombinations:
    def test_cartesian_product(self):
        grid = {"a": [1, 2], "b": ["x", "y"]}
        combos = _generate_param_combinations(grid)
        assert len(combos) == 4
        assert {"a": 1, "b": "x"} in combos
        assert {"a": 1, "b": "y"} in combos
        assert {"a": 2, "b": "x"} in combos
        assert {"a": 2, "b": "y"} in combos

    def test_single_value(self):
        grid = {"a": [1]}
        combos = _generate_param_combinations(grid)
        assert len(combos) == 1
        assert combos == [{"a": 1}]


# ---------------------------------------------------------------------------
# print_sweep_results
# ---------------------------------------------------------------------------


class TestPrintSweepResults:
    def test_no_crash(self, capsys):
        report_a = EvalReport(
            dataset_path="test.jsonl",
            search_mode="hybrid",
            num_questions=5,
            global_metrics={"ndcg@10": 0.810, "precision@10": 0.750},
        )
        report_b = EvalReport(
            dataset_path="test.jsonl",
            search_mode="knowledge_base",
            num_questions=5,
            global_metrics={"ndcg@10": 0.720, "precision@10": 0.680},
        )
        results = [
            SweepResult(params={"top_k": 10, "search_mode": "hybrid"}, report=report_a, target_score=0.810),
            SweepResult(params={"top_k": 10, "search_mode": "knowledge_base"}, report=report_b, target_score=0.720),
        ]
        print_sweep_results(results, "ndcg@10")
        captured = capsys.readouterr()
        assert "Parameter Sweep Results" in captured.out
        assert "ndcg@10" in captured.out
        assert "Configurations tested: 2" in captured.out


# ---------------------------------------------------------------------------
# load_report from JSON
# ---------------------------------------------------------------------------


class TestLoadReport:
    def test_round_trip(self, tmp_path: Path):
        original = EvalReport(
            dataset_path="test.jsonl",
            search_mode="hybrid",
            num_questions=3,
            global_metrics={"ndcg@10": 0.780, "precision@10": 0.700},
            slice_metrics={"table": {"ndcg@10": 0.600}},
        )

        json_path = tmp_path / "report.json"
        json_path.write_text(json.dumps(original.model_dump(), indent=2))

        loaded = load_report(json_path)

        assert loaded.dataset_path == original.dataset_path
        assert loaded.search_mode == original.search_mode
        assert loaded.num_questions == original.num_questions
        assert loaded.global_metrics == original.global_metrics
        assert loaded.slice_metrics == original.slice_metrics
        assert loaded.run_id == original.run_id
