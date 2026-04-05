"""Human-readable console report for evaluation results."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from idp_azure.evaluation.models import EvalReport, EvalResult

_BORDER = "═" * 55

_MAX_WORST = 5


def _composite_score(result: EvalResult) -> float | None:
    """Return the mean of all available numeric metrics for *result*.

    Returns ``None`` when no metrics are available so callers can filter
    un-scored questions out of the "worst performing" list.
    """
    scores: list[float] = list(result.retrieval_metrics.values())
    scores.extend(jr.score for jr in result.judge_results)
    if result.answer_correctness is not None:
        scores.append(result.answer_correctness)
    if not scores:
        return None
    return sum(scores) / len(scores)


def _fmt(value: float) -> str:
    return f"{value:.3f}"


def _get_metric(result: EvalResult, name: str) -> str:
    """Look up *name* in retrieval_metrics or judge_results and format it."""
    if name in result.retrieval_metrics:
        return f"{name}={_fmt(result.retrieval_metrics[name])}"
    for jr in result.judge_results:
        if jr.metric == name:
            return f"{name}={_fmt(jr.score)}"
    return ""


def print_report(report: EvalReport) -> None:
    """Print a human-readable evaluation report to *stdout*.

    Handles empty reports gracefully — prints header information followed
    by "No results" when the report contains no :class:`EvalResult` entries.
    """
    print(_BORDER)
    print(f"Evaluation Report — {report.run_id[:8]}")
    print(_BORDER)
    print(f"Dataset:     {report.dataset_path}")
    print(f"Search Mode: {report.search_mode}")
    print(f"Questions:   {report.num_questions}")
    print(f"Timestamp:   {report.timestamp}")

    if not report.results:
        print()
        print("No results")
        print(_BORDER)
        return

    # -- Global Metrics --------------------------------------------------------
    print()
    print(f"── Global Metrics {'─' * 37}")
    for key, value in report.global_metrics.items():
        print(f"  {key:<22s} {_fmt(value)}")

    # -- Slice Metrics ---------------------------------------------------------
    if report.slice_metrics:
        # Count questions per slice from results
        slice_counts: dict[str, int] = {}
        for r in report.results:
            slice_counts[r.question_type] = slice_counts.get(r.question_type, 0) + 1

        print()
        print(f"── Metrics by Slice {'─' * 36}")
        for slice_name, metrics in report.slice_metrics.items():
            count = slice_counts.get(slice_name, 0)
            print(f"  {slice_name} ({count} questions)")
            parts = [f"{k}: {_fmt(v)}" for k, v in metrics.items()]
            print(f"    {'  '.join(parts)}")

    # -- Worst Performing Questions --------------------------------------------
    scored = [(r, _composite_score(r)) for r in report.results]
    scored_valid = [(r, s) for r, s in scored if s is not None]
    scored_valid.sort(key=lambda t: t[1])
    worst = scored_valid[:_MAX_WORST]

    if worst:
        print()
        print(f"── Worst Performing Questions {'─' * 26}")
        for r, _ in worst:
            # Prefer ndcg and faithfulness as highlight metrics
            highlight_parts: list[str] = []
            ndcg_str = _get_metric(r, "ndcg@10")
            if ndcg_str:
                highlight_parts.append(ndcg_str)
            faith_str = _get_metric(r, "faithfulness")
            if faith_str:
                highlight_parts.append(faith_str)
            highlights = "  ".join(highlight_parts) if highlight_parts else "—"
            print(f"  {r.question_id:<6s} [{r.question_type:<10s}] {highlights}")

    print(_BORDER)
