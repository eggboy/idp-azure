"""Parameter sweep — test multiple retrieval configurations and compare."""

from __future__ import annotations

import itertools
import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from idp_azure.evaluation.runner import EvalRunConfig, run_evaluation

if TYPE_CHECKING:
    from idp_azure.evaluation.models import EvalReport

logger = logging.getLogger(__name__)

_BORDER = "═" * 55


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SweepConfig:
    """Configuration for a parameter sweep."""

    dataset_path: str
    param_grid: dict[str, list[Any]] = field(default_factory=dict)
    target_metric: str = "ndcg@10"
    run_judges: bool = False
    run_correctness: bool = False
    output_dir: str | None = None


@dataclass
class SweepResult:
    """A single configuration's evaluation result within a sweep."""

    params: dict[str, Any]
    report: EvalReport
    target_score: float


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_param_combinations(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Generate all combinations from the parameter grid (Cartesian product)."""
    if not param_grid:
        return [{}]
    keys = list(param_grid.keys())
    values = [param_grid[k] for k in keys]
    return [dict(zip(keys, combo, strict=True)) for combo in itertools.product(*values)]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_sweep(config: SweepConfig) -> list[SweepResult]:
    """Run evaluation for each parameter combination, sorted by target_metric (best first).

    The param_grid keys must match EvalRunConfig field names.
    Supported sweep params: ``top_k``, ``search_mode``.
    """
    combinations = _generate_param_combinations(config.param_grid)
    logger.info("Starting sweep with %d configurations", len(combinations))

    results: list[SweepResult] = []
    for idx, params in enumerate(combinations, start=1):
        logger.info("Sweep %d/%d: %s", idx, len(combinations), params)

        run_config = EvalRunConfig(
            dataset_path=config.dataset_path,
            search_mode=params.get("search_mode", "hybrid"),
            top_k=params.get("top_k", 10),
            run_judges=config.run_judges,
            run_correctness=config.run_correctness,
            output_path=None,
        )

        report = run_evaluation(run_config)
        target_score = report.global_metrics.get(config.target_metric, 0.0)

        results.append(SweepResult(params=params, report=report, target_score=target_score))

    results.sort(key=lambda r: r.target_score, reverse=True)
    print_sweep_results(results, config.target_metric)
    return results


def print_sweep_results(results: list[SweepResult], target_metric: str = "ndcg@10") -> None:
    """Print sweep results as a ranked table."""
    print(_BORDER)
    print("Parameter Sweep Results")
    print(_BORDER)
    print(f"Target metric: {target_metric}")
    print(f"Configurations tested: {len(results)}")
    print()

    if not results:
        print("No results")
        print(_BORDER)
        return

    # Collect all param keys and extra metric names for display
    param_keys = list(dict.fromkeys(k for r in results for k in r.params))

    extra_metrics: list[str] = []
    for r in results:
        for m in r.report.global_metrics:
            if m != target_metric and m not in extra_metrics:
                extra_metrics.append(m)

    # Header
    header_parts = ["Rank"]
    col_widths = [6]
    for pk in param_keys:
        w = max(len(pk), 6) + 2
        header_parts.append(pk)
        col_widths.append(w)
    header_parts.append(target_metric)
    col_widths.append(max(len(target_metric), 8) + 2)
    for em in extra_metrics:
        header_parts.append(em)
        col_widths.append(max(len(em), 8) + 2)

    header = ""
    for part, width in zip(header_parts, col_widths, strict=True):
        header += f"{part:<{width}s}"
    print(header)

    # Rows
    for rank, sr in enumerate(results, start=1):
        row = f"{rank:<6d}"
        for pk, w in zip(param_keys, col_widths[1 : 1 + len(param_keys)], strict=True):
            row += f"{sr.params.get(pk, '')!s:<{w}s}"
        row += f"{sr.target_score:<{col_widths[1 + len(param_keys)]}.3f}"
        for em, w in zip(extra_metrics, col_widths[2 + len(param_keys) :], strict=True):
            val = sr.report.global_metrics.get(em, 0.0)
            row += f"{val:<{w}.3f}"
        print(row)

    print(_BORDER)
