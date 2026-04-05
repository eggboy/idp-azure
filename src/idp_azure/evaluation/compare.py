"""Compare evaluation reports and detect regressions."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from idp_azure.evaluation.models import EvalReport

logger = logging.getLogger(__name__)

_UNCHANGED_THRESHOLD = 0.001
_BORDER = "═" * 55
_SECTION = "─" * 55


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MetricDelta:
    """Change in a single metric between two runs."""

    metric: str
    baseline: float
    experiment: float
    delta: float
    pct_change: float
    improved: bool


@dataclass
class ComparisonResult:
    """Result of comparing two evaluation reports."""

    baseline_run_id: str
    experiment_run_id: str
    global_deltas: list[MetricDelta] = field(default_factory=list)
    slice_deltas: dict[str, list[MetricDelta]] = field(default_factory=dict)
    regressions: list[MetricDelta] = field(default_factory=list)
    improvements: list[MetricDelta] = field(default_factory=list)


@dataclass
class ThresholdResult:
    """Result of checking metrics against thresholds."""

    passed: bool
    failures: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _compute_delta(
    metric: str,
    baseline: float,
    experiment: float,
    higher_is_better: bool,
) -> MetricDelta:
    delta = experiment - baseline
    pct_change = (delta / baseline) * 100 if baseline != 0 else 0.0
    improved = (delta > 0) if higher_is_better else (delta < 0)
    return MetricDelta(
        metric=metric,
        baseline=baseline,
        experiment=experiment,
        delta=delta,
        pct_change=pct_change,
        improved=improved,
    )


def _compute_metric_deltas(
    baseline_metrics: dict[str, float],
    experiment_metrics: dict[str, float],
    higher_is_better_set: set[str],
) -> list[MetricDelta]:
    deltas: list[MetricDelta] = []
    all_keys = list(dict.fromkeys([*baseline_metrics, *experiment_metrics]))
    for key in all_keys:
        if key in baseline_metrics and key in experiment_metrics:
            deltas.append(
                _compute_delta(key, baseline_metrics[key], experiment_metrics[key], key in higher_is_better_set)
            )
    return deltas


def _is_unchanged(delta: MetricDelta) -> bool:
    return abs(delta.delta) < _UNCHANGED_THRESHOLD


# ---------------------------------------------------------------------------
# Public API — comparison
# ---------------------------------------------------------------------------


def load_report(path: str | Path) -> EvalReport:
    """Load an EvalReport from a JSON file."""
    text = Path(path).read_text()
    data = json.loads(text)
    return EvalReport(**data)


def compare_reports(
    baseline: EvalReport,
    experiment: EvalReport,
    higher_is_better: set[str] | None = None,
) -> ComparisonResult:
    """Compare two evaluation reports and compute metric deltas.

    Args:
        baseline: The reference report (before changes).
        experiment: The new report (after changes).
        higher_is_better: Set of metric names where higher = better.
            Defaults to ALL metrics being "higher is better".

    Returns:
        ComparisonResult with deltas, regressions, and improvements.
    """
    all_metric_names = {*baseline.global_metrics, *experiment.global_metrics}
    for slc in [*baseline.slice_metrics.values(), *experiment.slice_metrics.values()]:
        all_metric_names.update(slc)

    hib = higher_is_better if higher_is_better is not None else all_metric_names

    global_deltas = _compute_metric_deltas(baseline.global_metrics, experiment.global_metrics, hib)

    slice_deltas: dict[str, list[MetricDelta]] = {}
    all_slices = list(dict.fromkeys([*baseline.slice_metrics, *experiment.slice_metrics]))
    for slice_name in all_slices:
        b_metrics = baseline.slice_metrics.get(slice_name, {})
        e_metrics = experiment.slice_metrics.get(slice_name, {})
        slice_deltas[slice_name] = _compute_metric_deltas(b_metrics, e_metrics, hib)

    all_deltas = [*global_deltas]
    for sd in slice_deltas.values():
        all_deltas.extend(sd)

    regressions = [d for d in all_deltas if not d.improved and not _is_unchanged(d)]
    improvements = [d for d in all_deltas if d.improved and not _is_unchanged(d)]

    return ComparisonResult(
        baseline_run_id=baseline.run_id,
        experiment_run_id=experiment.run_id,
        global_deltas=global_deltas,
        slice_deltas=slice_deltas,
        regressions=regressions,
        improvements=improvements,
    )


def print_comparison(result: ComparisonResult) -> None:
    """Print human-readable comparison to stdout."""
    print(_BORDER)
    print("Report Comparison")
    print(_BORDER)
    print(f"Baseline:   {result.baseline_run_id[:8]}")
    print(f"Experiment: {result.experiment_run_id[:8]}")

    def _indicator(d: MetricDelta) -> str:
        if _is_unchanged(d):
            return "─"
        return "▲" if d.improved else "▼"

    def _print_deltas(deltas: list[MetricDelta]) -> None:
        print(f"{'Metric':<22s}{'Baseline':>10s}{'Experiment':>12s}{'Delta':>9s}{'Change':>9s}")
        for d in deltas:
            sign = "+" if d.delta >= 0 else ""
            print(
                f"{d.metric:<22s}{d.baseline:>10.3f}{d.experiment:>12.3f}"
                f"{sign + f'{d.delta:.3f}':>9s}{d.pct_change:>+8.1f}%  {_indicator(d)}"
            )

    print()
    print(f"── Global Metrics {'─' * 37}")
    _print_deltas(result.global_deltas)

    for slice_name, deltas in result.slice_deltas.items():
        print()
        print(f"── Slice: {slice_name} {'─' * (44 - len(slice_name))}")
        _print_deltas(deltas)

    all_deltas = [*result.global_deltas]
    for sd in result.slice_deltas.values():
        all_deltas.extend(sd)

    n_improved = len([d for d in all_deltas if d.improved and not _is_unchanged(d)])
    n_regressed = len([d for d in all_deltas if not d.improved and not _is_unchanged(d)])
    n_unchanged = len([d for d in all_deltas if _is_unchanged(d)])

    print()
    print(f"── Summary {'─' * 44}")
    print(f"Improvements: {n_improved}    Regressions: {n_regressed}    Unchanged: {n_unchanged}")
    print(_BORDER)


# ---------------------------------------------------------------------------
# Public API — regression gate
# ---------------------------------------------------------------------------


def check_thresholds(
    report: EvalReport,
    thresholds: dict[str, float],
) -> ThresholdResult:
    """Check if report metrics meet minimum thresholds.

    Args:
        report: The evaluation report to check.
        thresholds: Dict of metric_name -> minimum acceptable value.

    Returns:
        ThresholdResult with pass/fail and details on failures.
    """
    failures: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    for metric, threshold in thresholds.items():
        actual = report.global_metrics.get(metric, 0.0)
        if actual < threshold:
            failures.append({
                "metric": metric,
                "threshold": threshold,
                "actual": actual,
                "shortfall": actual - threshold,
            })
        elif actual < threshold * 1.1:
            warnings.append({
                "metric": metric,
                "threshold": threshold,
                "actual": actual,
            })

    return ThresholdResult(
        passed=len(failures) == 0,
        failures=failures,
        warnings=warnings,
    )


def print_threshold_result(result: ThresholdResult) -> None:
    """Print threshold check results to stdout."""
    print(f"── Regression Gate {'─' * 36}")

    for f in result.failures:
        print(f"✗ {f['metric']:<18s}{f['actual']:.3f} < {f['threshold']:.3f}  (shortfall: {f['shortfall']:+.3f})")

    for w in result.warnings:
        print(f"⚠ {w['metric']:<18s}{w['actual']:.3f} ≥ {w['threshold']:.3f}  (within 10% of threshold)")

    status = "PASS" if result.passed else "FAIL"
    n_fail = len(result.failures)
    if result.passed:
        print(f"\nRESULT: {status}")
    else:
        label = "threshold" if n_fail == 1 else "thresholds"
        print(f"\nRESULT: {status} ({n_fail} {label} not met)")

    print(_SECTION)
