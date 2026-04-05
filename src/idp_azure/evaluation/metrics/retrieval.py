from __future__ import annotations

import math
from collections import defaultdict


def precision_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of top-K results that are relevant."""
    if k <= 0 or not retrieved_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    return sum(1 for doc_id in top_k if doc_id in relevant_ids) / len(top_k)


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Fraction of relevant items found in top-K results."""
    if not relevant_ids:
        return 0.0
    if k <= 0:
        return 0.0
    top_k = retrieved_ids[:k]
    return sum(1 for doc_id in top_k if doc_id in relevant_ids) / len(relevant_ids)


def ndcg_at_k(
    retrieved_ids: list[str],
    relevance_grades: dict[str, int],
    k: int,
) -> float:
    """Normalized Discounted Cumulative Gain at K.

    DCG  = Σ (2^rel_i - 1) / log2(i + 2)   for i in 0..min(k, len)-1
    IDCG = same formula applied to the ideal (descending) ranking
    """
    if k <= 0 or not relevance_grades:
        return 0.0

    top_k = retrieved_ids[:k]

    # DCG over actual retrieval order
    dcg = 0.0
    for i, doc_id in enumerate(top_k):
        rel = relevance_grades.get(doc_id, 0)
        dcg += (2**rel - 1) / math.log2(i + 2)

    # IDCG: best possible ordering of *all* graded documents, truncated to k
    ideal_grades = sorted(relevance_grades.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_grades):
        idcg += (2**rel - 1) / math.log2(i + 2)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def mrr(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Reciprocal Rank — 1/rank of the first relevant result."""
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            return 1.0 / (i + 1)
    return 0.0


def hit_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """1.0 if any relevant result appears in top-K, else 0.0."""
    if k <= 0:
        return 0.0
    return 1.0 if any(doc_id in relevant_ids for doc_id in retrieved_ids[:k]) else 0.0


def average_precision(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Average Precision — mean of precision@k at each relevant hit position."""
    if not relevant_ids:
        return 0.0
    hits = 0
    sum_precision = 0.0
    for i, doc_id in enumerate(retrieved_ids):
        if doc_id in relevant_ids:
            hits += 1
            sum_precision += hits / (i + 1)
    if hits == 0:
        return 0.0
    return sum_precision / len(relevant_ids)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def compute_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    relevance_grades: dict[str, int] | None = None,
    k: int = 10,
) -> dict[str, float]:
    """Compute all retrieval metrics for a single query."""
    if relevance_grades is None:
        relevance_grades = {doc_id: 1 for doc_id in relevant_ids}

    return {
        f"precision@{k}": precision_at_k(retrieved_ids, relevant_ids, k),
        f"recall@{k}": recall_at_k(retrieved_ids, relevant_ids, k),
        f"ndcg@{k}": ndcg_at_k(retrieved_ids, relevance_grades, k),
        "mrr": mrr(retrieved_ids, relevant_ids),
        f"hit@{k}": hit_at_k(retrieved_ids, relevant_ids, k),
        "average_precision": average_precision(retrieved_ids, relevant_ids),
    }


def aggregate_metrics(per_query_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Average metrics across queries."""
    if not per_query_metrics:
        return {}
    all_keys = per_query_metrics[0].keys()
    return {key: sum(m[key] for m in per_query_metrics) / len(per_query_metrics) for key in all_keys}


def aggregate_by_slice(
    per_query_metrics: list[dict[str, float]],
    question_types: list[str],
) -> dict[str, dict[str, float]]:
    """Aggregate metrics grouped by question_type slice."""
    buckets: dict[str, list[dict[str, float]]] = defaultdict(list)
    for metrics, qtype in zip(per_query_metrics, question_types, strict=True):
        buckets[qtype].append(metrics)
    return {qtype: aggregate_metrics(group) for qtype, group in buckets.items()}
