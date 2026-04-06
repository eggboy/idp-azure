"""CLI entry point for running evaluations.

Usage::

    uv run python -m idp_azure.evaluation --dataset data/eval/sample_dataset.jsonl
    uv run python -m idp_azure.evaluation run --dataset data/eval/dataset.jsonl --output report.json
    uv run python -m idp_azure.evaluation compare baseline.json experiment.json
    uv run python -m idp_azure.evaluation check report.json --threshold ndcg@10=0.7
    uv run python -m idp_azure.evaluation sweep --dataset data/eval/dataset.jsonl --top-k 5,10,20
"""

from __future__ import annotations

import argparse
import sys

# ---------------------------------------------------------------------------
# Subcommand: run
# ---------------------------------------------------------------------------


def _add_run_args(parser: argparse.ArgumentParser) -> None:
    """Add the standard ``run`` arguments to *parser*."""
    parser.add_argument("--dataset", required=True, help="Path to JSONL evaluation dataset")
    parser.add_argument("--output", "-o", default=None, help="Path to save JSON report (optional)")
    parser.add_argument(
        "--mode", default="hybrid", choices=["hybrid", "knowledge_base"], help="Search mode (default: hybrid)"
    )
    parser.add_argument("--top-k", type=int, default=10, help="Number of retrieval results (default: 10)")
    parser.add_argument("--no-judges", action="store_true", help="Skip LLM-as-Judge evaluation")
    parser.add_argument("--no-retrieval", action="store_true", help="Skip retrieval (pre-computed traces)")
    parser.add_argument("--no-correctness", action="store_true", help="Skip embedding-based answer correctness")
    parser.add_argument("--judge-model", default=None, help="Override judge model (default: gpt-4o-mini)")


def _handle_run(args: argparse.Namespace) -> None:
    from idp_azure.evaluation.metrics.answer import JudgeConfig
    from idp_azure.evaluation.runner import EvalRunConfig, run_evaluation

    judge_config: JudgeConfig | None = None
    if args.judge_model:
        judge_config = JudgeConfig(model=args.judge_model)

    config = EvalRunConfig(
        dataset_path=args.dataset,
        search_mode=args.mode,
        top_k=args.top_k,
        run_retrieval=not args.no_retrieval,
        run_judges=not args.no_judges,
        run_correctness=not args.no_correctness,
        judge_config=judge_config,
        output_path=args.output,
    )
    run_evaluation(config)


# ---------------------------------------------------------------------------
# Subcommand: compare
# ---------------------------------------------------------------------------


def _handle_compare(args: argparse.Namespace) -> None:
    from idp_azure.evaluation.compare import compare_reports, load_report, print_comparison

    baseline = load_report(args.baseline)
    experiment = load_report(args.experiment)
    result = compare_reports(baseline, experiment)
    print_comparison(result)


# ---------------------------------------------------------------------------
# Subcommand: check
# ---------------------------------------------------------------------------


def _parse_threshold(value: str) -> tuple[str, float]:
    """Parse ``metric=value`` into ``(metric, float_value)``."""
    if "=" not in value:
        msg = f"Invalid threshold format: {value!r}  (expected metric=value)"
        raise argparse.ArgumentTypeError(msg)
    metric, _, raw = value.partition("=")
    try:
        return metric.strip(), float(raw.strip())
    except ValueError as exc:
        msg = f"Invalid threshold value for {metric!r}: {raw!r}"
        raise argparse.ArgumentTypeError(msg) from exc


def _handle_check(args: argparse.Namespace) -> None:
    from idp_azure.evaluation.compare import check_thresholds, load_report, print_threshold_result

    report = load_report(args.report)
    thresholds: dict[str, float] = {}
    for t in args.threshold:
        metric, value = _parse_threshold(t)
        thresholds[metric] = value

    result = check_thresholds(report, thresholds)
    print_threshold_result(result)
    if not result.passed:
        sys.exit(1)


# ---------------------------------------------------------------------------
# Subcommand: sweep
# ---------------------------------------------------------------------------


def _handle_sweep(args: argparse.Namespace) -> None:
    from idp_azure.evaluation.sweep import SweepConfig, run_sweep

    param_grid: dict[str, list] = {}
    if args.top_k:
        param_grid["top_k"] = [int(v) for v in args.top_k.split(",")]
    if args.search_mode:
        param_grid["search_mode"] = [v.strip() for v in args.search_mode.split(",")]

    config = SweepConfig(
        dataset_path=args.dataset,
        param_grid=param_grid,
        target_metric=args.target,
        run_judges=args.judges,
        run_correctness=args.correctness,
        output_dir=args.output_dir,
    )
    run_sweep(config)


# ---------------------------------------------------------------------------
# Parser construction
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m idp_azure.evaluation",
        description="RAG evaluation pipeline — run, compare, check, or sweep",
    )
    subparsers = parser.add_subparsers(dest="command")

    # -- run (also the default when no subcommand is given) ---
    run_parser = subparsers.add_parser("run", help="Run the evaluation pipeline")
    _add_run_args(run_parser)
    run_parser.set_defaults(func=_handle_run)

    # -- compare ---
    cmp_parser = subparsers.add_parser("compare", help="Compare two evaluation reports")
    cmp_parser.add_argument("baseline", help="Path to baseline report JSON")
    cmp_parser.add_argument("experiment", help="Path to experiment report JSON")
    cmp_parser.set_defaults(func=_handle_compare)

    # -- check ---
    chk_parser = subparsers.add_parser("check", help="Check report metrics against thresholds")
    chk_parser.add_argument("report", help="Path to evaluation report JSON")
    chk_parser.add_argument(
        "--threshold", "-t", action="append", required=True, help="Threshold as metric=value (repeatable)"
    )
    chk_parser.set_defaults(func=_handle_check)

    # -- sweep ---
    swp_parser = subparsers.add_parser("sweep", help="Run a parameter sweep")
    swp_parser.add_argument("--dataset", required=True, help="Path to JSONL evaluation dataset")
    swp_parser.add_argument("--top-k", default=None, help="Comma-separated top_k values (e.g. 5,10,20)")
    swp_parser.add_argument("--search-mode", default=None, help="Comma-separated search modes")
    swp_parser.add_argument("--target", default="ndcg@10", help="Target metric to rank by (default: ndcg@10)")
    swp_parser.add_argument("--judges", action="store_true", help="Run LLM-as-Judge (default: off for sweeps)")
    swp_parser.add_argument("--correctness", action="store_true", help="Run answer correctness (default: off)")
    swp_parser.add_argument("--output-dir", default=None, help="Directory to save individual reports")
    swp_parser.set_defaults(func=_handle_sweep)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the appropriate handler."""
    parser = _build_parser()

    # Backward compatibility: if no subcommand is given, treat as "run".
    # Detect by doing a quick pre-parse — if command is None and there are
    # args that look like run args (--dataset), prepend "run".
    raw = argv if argv is not None else sys.argv[1:]
    if raw and raw[0] not in ("run", "compare", "check", "sweep", "-h", "--help"):
        raw = ["run", *raw]
    elif not raw:
        parser.print_help()
        return

    args = parser.parse_args(raw)

    from idp_azure.shared.logging_config import configure_logging

    configure_logging(fmt="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
