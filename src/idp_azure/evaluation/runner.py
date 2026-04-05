"""Evaluation runner — orchestrates the full RAG evaluation pipeline."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import asdict, dataclass

from idp_azure.evaluation.dataset import load_dataset
from idp_azure.evaluation.metrics.answer import (
    JudgeConfig,
    check_citation_accuracy,
    compute_answer_correctness,
    detect_abstention,
    judge_completeness,
    judge_faithfulness,
    judge_relevance,
)
from idp_azure.evaluation.metrics.retrieval import (
    aggregate_by_slice,
    aggregate_metrics,
    compute_retrieval_metrics,
)
from idp_azure.evaluation.models import (
    EvalQuestion,
    EvalReport,
    EvalResult,
    JudgeResult,
    RetrievalTrace,
)
from idp_azure.evaluation.reporters.console_reporter import print_report
from idp_azure.evaluation.reporters.json_reporter import save_json_report

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class EvalRunConfig:
    """Configuration for an evaluation run."""

    dataset_path: str
    search_mode: str = "hybrid"
    top_k: int = 10
    run_retrieval: bool = True
    run_judges: bool = True
    run_correctness: bool = True
    judge_config: JudgeConfig | None = None
    output_path: str | None = None


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _run_retrieval(
    question: EvalQuestion,
    search_mode: str,
    top_k: int,
) -> tuple[RetrievalTrace, str]:
    """Run retrieval for a single question and return ``(trace, answer)``.

    Imports :class:`~idp_azure.application.query_service.QueryService` lazily
    so the module stays importable without Azure credentials.
    """
    from idp_azure.application.query_service import QueryService
    from idp_azure.config import SearchMode, get_settings

    settings = get_settings()
    settings.search.search_mode = SearchMode(search_mode)
    service = QueryService(settings=settings)

    messages = question.conversation_history if question.conversation_history else None

    start = time.perf_counter()
    result = service.query(question.question, messages=messages)
    elapsed_ms = (time.perf_counter() - start) * 1000

    chunk_ids: list[str] = []
    doc_ids: list[str] = []
    scores: list[float | None] = []

    for ref in result.references:
        chunk_ids.append(ref.get("id", ""))
        source_data = ref.get("source_data", {})
        if isinstance(source_data, dict):
            doc_ids.append(source_data.get("source_file", ""))
        else:
            doc_ids.append("")
        scores.append(ref.get("reranker_score"))

    trace = RetrievalTrace(
        question_id=question.id,
        query=question.question,
        search_mode=search_mode,
        retrieved_chunk_ids=chunk_ids,
        retrieved_doc_ids=doc_ids,
        reranker_scores=scores,
        retrieved_content=[result.content] if result.content else [],
        latency_ms=elapsed_ms,
        top_k=top_k,
    )
    return trace, result.content


def _run_judges(
    question: EvalQuestion,
    answer: str,
    context: str,
    config: JudgeConfig | None = None,
) -> list[JudgeResult]:
    """Run all LLM-as-Judge evaluations on a single answer."""
    results: list[JudgeResult] = []
    results.append(judge_faithfulness(question.question, answer, context, config=config))
    results.append(judge_relevance(question.question, answer, config=config))
    results.append(
        judge_completeness(question.question, answer, question.expected_answer, config=config),
    )
    return results


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_evaluation(config: EvalRunConfig) -> EvalReport:
    """Run a full evaluation pipeline.

    Steps:
        1. Load and validate the dataset.
        2. For each question evaluate retrieval, judges, and correctness.
        3. Aggregate global and per-slice metrics.
        4. Optionally save a JSON report and print a console summary.

    Returns:
        A fully populated :class:`EvalReport`.
    """
    questions = load_dataset(config.dataset_path)
    logger.info("Loaded %d questions from %s", len(questions), config.dataset_path)

    per_query_metrics: list[dict[str, float]] = []
    question_types: list[str] = []
    results: list[EvalResult] = []
    judge_scores: dict[str, list[float]] = defaultdict(list)
    correctness_scores: list[float] = []

    for idx, question in enumerate(questions, start=1):
        logger.info("Evaluating question %d/%d: %s", idx, len(questions), question.id)

        try:
            answer = ""
            trace: RetrievalTrace | None = None
            context = ""

            # -- Retrieval -----------------------------------------------------
            if config.run_retrieval:
                trace, answer = _run_retrieval(question, config.search_mode, config.top_k)
                context = "\n\n".join(trace.retrieved_content)

            # -- Retrieval metrics ---------------------------------------------
            retrieval_metrics: dict[str, float] = {}
            if trace:
                retrieval_metrics = compute_retrieval_metrics(
                    retrieved_ids=trace.retrieved_chunk_ids,
                    relevant_ids=set(question.relevant_chunk_ids),
                    relevance_grades=question.relevance_grades or None,
                    k=config.top_k,
                )
                per_query_metrics.append(retrieval_metrics)
                question_types.append(question.question_type)

            # -- LLM-as-Judge --------------------------------------------------
            judge_results: list[JudgeResult] = []
            if config.run_judges and answer:
                judge_results = _run_judges(question, answer, context, config.judge_config)
                for jr in judge_results:
                    judge_scores[jr.metric].append(jr.score)

            # -- Answer correctness --------------------------------------------
            answer_correctness: float | None = None
            if config.run_correctness and answer and question.expected_answer:
                answer_correctness = compute_answer_correctness(
                    answer,
                    question.expected_answer,
                    config=config.judge_config,
                )
                correctness_scores.append(answer_correctness)

            # -- Citation accuracy (logged, not stored) ------------------------
            if trace and answer:
                citation_info = check_citation_accuracy(
                    answer,
                    trace.retrieved_content,
                    trace.retrieved_doc_ids,
                )
                logger.info("Citation accuracy for %s: %s", question.id, citation_info)

            # -- Abstention (logged, not stored) -------------------------------
            if answer:
                is_abstention = detect_abstention(answer)
                if is_abstention:
                    logger.info("Abstention detected for %s", question.id)

            # -- Build result --------------------------------------------------
            results.append(
                EvalResult(
                    question_id=question.id,
                    question=question.question,
                    question_type=question.question_type,
                    generated_answer=answer,
                    trace=trace,
                    retrieval_metrics=retrieval_metrics,
                    judge_results=judge_results,
                    answer_correctness=answer_correctness,
                ),
            )

        except Exception:
            logger.exception("Error evaluating question %s — skipping", question.id)
            results.append(
                EvalResult(
                    question_id=question.id,
                    question=question.question,
                    question_type=question.question_type,
                ),
            )

    # -- Aggregation -----------------------------------------------------------
    global_metrics = aggregate_metrics(per_query_metrics) if per_query_metrics else {}
    slice_metrics = aggregate_by_slice(per_query_metrics, question_types) if per_query_metrics else {}

    # Merge judge score averages into global metrics
    for metric_name, scores in judge_scores.items():
        if scores:
            global_metrics[metric_name] = sum(scores) / len(scores)

    if correctness_scores:
        global_metrics["answer_correctness"] = sum(correctness_scores) / len(correctness_scores)

    # -- Build report ----------------------------------------------------------
    config_dict = {k: v for k, v in asdict(config).items() if k != "judge_config"}
    if config.judge_config is not None:
        config_dict["judge_config"] = asdict(config.judge_config)

    report = EvalReport(
        dataset_path=config.dataset_path,
        search_mode=config.search_mode,
        num_questions=len(questions),
        global_metrics=global_metrics,
        slice_metrics=slice_metrics,
        results=results,
        config=config_dict,
    )

    # -- Output ----------------------------------------------------------------
    if config.output_path:
        saved = save_json_report(report, config.output_path)
        logger.info("JSON report saved to %s", saved)

    print_report(report)

    return report
