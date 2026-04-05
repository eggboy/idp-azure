"""JSON report serialization and persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from idp_azure.evaluation.models import EvalReport


def generate_json_report(report: EvalReport) -> str:
    """Serialize *report* to a formatted JSON string.

    Uses ``report.model_dump()`` with ``json.dumps`` for human-readable output.
    ``default=str`` ensures non-serializable values (e.g. ``datetime``) are
    converted gracefully.
    """
    return json.dumps(report.model_dump(), indent=2, default=str)


def save_json_report(report: EvalReport, output_path: str | Path) -> Path:
    """Save a JSON report to *output_path*, creating parent directories if needed.

    Returns the resolved :class:`~pathlib.Path` to the written file.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(generate_json_report(report), encoding="utf-8")
    return path
