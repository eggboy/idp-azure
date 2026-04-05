"""Dataset loading and validation for evaluation question sets."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from idp_azure.evaluation.models import EvalQuestion

logger = logging.getLogger(__name__)


def load_dataset(path: str | Path) -> list[EvalQuestion]:
    """Load an evaluation dataset from a JSONL file.

    Each line must be a JSON object that conforms to the ``EvalQuestion`` schema.
    Blank lines are silently skipped; malformed lines are logged as warnings.

    Raises:
        ValueError: If the file does not exist or yields zero valid questions.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise ValueError(f"Dataset file not found: {file_path}")

    questions: list[EvalQuestion] = []

    with file_path.open(encoding="utf-8") as fh:
        for line_num, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                questions.append(EvalQuestion.model_validate(data))
            except (json.JSONDecodeError, ValidationError) as exc:
                logger.warning("Skipping line %d: %s", line_num, exc)

    if not questions:
        raise ValueError(f"No valid questions found in {file_path}")

    return questions


def validate_dataset(questions: list[EvalQuestion]) -> dict[str, Any]:
    """Return a summary of dataset composition and potential issues."""
    type_counts: dict[str, int] = {}
    has_grades = 0
    has_answers = 0
    has_history = 0
    warnings: list[str] = []

    no_chunk_ids = 0

    for q in questions:
        type_counts[q.question_type] = type_counts.get(q.question_type, 0) + 1
        if q.relevance_grades:
            has_grades += 1
        if q.expected_answer:
            has_answers += 1
        if q.conversation_history:
            has_history += 1
        if not q.relevant_chunk_ids:
            no_chunk_ids += 1

    if no_chunk_ids:
        warnings.append(f"{no_chunk_ids} questions have no relevant_chunk_ids")

    missing_answers = len(questions) - has_answers
    if missing_answers:
        warnings.append(f"{missing_answers} questions have no expected_answer")

    return {
        "total_questions": len(questions),
        "question_types": type_counts,
        "has_relevance_grades": has_grades,
        "has_expected_answers": has_answers,
        "has_conversation_history": has_history,
        "warnings": warnings,
    }
