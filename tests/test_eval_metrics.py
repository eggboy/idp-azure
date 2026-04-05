from __future__ import annotations

import math

import pytest

from idp_azure.evaluation.metrics.retrieval import (
    aggregate_by_slice,
    aggregate_metrics,
    average_precision,
    compute_retrieval_metrics,
    hit_at_k,
    mrr,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)

# ---------------------------------------------------------------------------
# precision_at_k
# ---------------------------------------------------------------------------


class TestPrecisionAtK:
    def test_basic(self):
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = {"a", "c", "e"}
        assert precision_at_k(retrieved, relevant, k=5) == pytest.approx(0.6)

    def test_k_larger_than_results(self):
        retrieved = ["a", "b"]
        relevant = {"a", "b"}
        assert precision_at_k(retrieved, relevant, k=10) == pytest.approx(1.0)

    def test_k_zero(self):
        assert precision_at_k(["a"], {"a"}, k=0) == 0.0

    def test_k_negative(self):
        assert precision_at_k(["a"], {"a"}, k=-1) == 0.0

    def test_empty_retrieved(self):
        assert precision_at_k([], {"a"}, k=5) == 0.0

    def test_all_relevant(self):
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(1.0)

    def test_none_relevant(self):
        retrieved = ["x", "y", "z"]
        relevant = {"a", "b"}
        assert precision_at_k(retrieved, relevant, k=3) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# recall_at_k
# ---------------------------------------------------------------------------


class TestRecallAtK:
    def test_basic(self):
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = {"a", "c", "f"}
        assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(2.0 / 3.0)

    def test_all_found(self):
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(1.0)

    def test_none_found(self):
        retrieved = ["x", "y"]
        relevant = {"a", "b"}
        assert recall_at_k(retrieved, relevant, k=5) == pytest.approx(0.0)

    def test_empty_relevant(self):
        assert recall_at_k(["a", "b"], set(), k=5) == 0.0

    def test_k_zero(self):
        assert recall_at_k(["a"], {"a"}, k=0) == 0.0


# ---------------------------------------------------------------------------
# ndcg_at_k
# ---------------------------------------------------------------------------


class TestNdcgAtK:
    def test_perfect_ranking(self):
        retrieved = ["a", "b"]
        grades = {"a": 3, "b": 1}
        assert ndcg_at_k(retrieved, grades, k=2) == pytest.approx(1.0)

    def test_irrelevant_results(self):
        retrieved = ["x", "y", "z"]
        grades = {"a": 3, "b": 2}
        assert ndcg_at_k(retrieved, grades, k=3) == pytest.approx(0.0)

    def test_known_example(self):
        retrieved = ["a", "b", "c"]
        grades = {"a": 3, "c": 1}
        k = 3
        # DCG = (2^3-1)/log2(2) + (2^0-1)/log2(3) + (2^1-1)/log2(4)
        #     = 7/1 + 0/log2(3) + 1/2 = 7.5
        dcg = 7.0 / math.log2(2) + 0.0 / math.log2(3) + 1.0 / math.log2(4)
        # IDCG with ideal order [grade=3, grade=1]: positions 1,2
        idcg = 7.0 / math.log2(2) + 1.0 / math.log2(3)
        expected = dcg / idcg
        assert ndcg_at_k(retrieved, grades, k=k) == pytest.approx(expected)

    def test_empty_grades(self):
        assert ndcg_at_k(["a", "b"], {}, k=3) == 0.0

    def test_k_zero(self):
        assert ndcg_at_k(["a"], {"a": 1}, k=0) == 0.0

    def test_single_relevant(self):
        retrieved = ["a"]
        grades = {"a": 2}
        # DCG = (2^2-1)/log2(2) = 3.0; IDCG = same → 1.0
        assert ndcg_at_k(retrieved, grades, k=1) == pytest.approx(1.0)

    def test_all_zero_grades(self):
        grades = {"a": 0, "b": 0}
        assert ndcg_at_k(["a", "b"], grades, k=2) == 0.0


# ---------------------------------------------------------------------------
# mrr
# ---------------------------------------------------------------------------


class TestMRR:
    def test_first_relevant(self):
        assert mrr(["a", "b", "c"], {"a"}) == pytest.approx(1.0)

    def test_third_relevant(self):
        assert mrr(["x", "y", "a"], {"a", "b"}) == pytest.approx(1.0 / 3.0)

    def test_no_relevant(self):
        assert mrr(["x", "y"], {"a"}) == 0.0

    def test_empty_retrieved(self):
        assert mrr([], {"a"}) == 0.0


# ---------------------------------------------------------------------------
# hit_at_k
# ---------------------------------------------------------------------------


class TestHitAtK:
    def test_hit(self):
        assert hit_at_k(["x", "a", "y"], {"a"}, k=3) == 1.0

    def test_miss(self):
        assert hit_at_k(["x", "y", "a"], {"a"}, k=2) == 0.0

    def test_k_zero(self):
        assert hit_at_k(["a"], {"a"}, k=0) == 0.0

    def test_empty(self):
        assert hit_at_k([], {"a"}, k=5) == 0.0


# ---------------------------------------------------------------------------
# average_precision
# ---------------------------------------------------------------------------


class TestAveragePrecision:
    def test_known_example(self):
        # retrieved: [R, I, R, I, R]  relevant = {a, c, e}
        retrieved = ["a", "b", "c", "d", "e"]
        relevant = {"a", "c", "e"}
        # hit@1: prec=1/1, hit@3: prec=2/3, hit@5: prec=3/5
        expected = (1.0 / 1 + 2.0 / 3 + 3.0 / 5) / 3
        assert average_precision(retrieved, relevant) == pytest.approx(expected)

    def test_all_relevant(self):
        retrieved = ["a", "b", "c"]
        relevant = {"a", "b", "c"}
        # prec@1=1, prec@2=1, prec@3=1 → AP=1.0
        assert average_precision(retrieved, relevant) == pytest.approx(1.0)

    def test_no_relevant(self):
        assert average_precision(["x", "y"], {"a"}) == pytest.approx(0.0)

    def test_empty_relevant_set(self):
        assert average_precision(["a"], set()) == 0.0

    def test_relevant_not_retrieved(self):
        # 1 of 3 relevant found
        retrieved = ["a", "x", "y"]
        relevant = {"a", "b", "c"}
        # Only hit at position 1: prec=1/1; divide by |relevant|=3
        assert average_precision(retrieved, relevant) == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# compute_retrieval_metrics
# ---------------------------------------------------------------------------


class TestComputeRetrievalMetrics:
    def test_returns_all_keys(self):
        result = compute_retrieval_metrics(["a", "b"], {"a"}, k=5)
        assert "precision@5" in result
        assert "recall@5" in result
        assert "ndcg@5" in result
        assert "mrr" in result
        assert "hit@5" in result
        assert "average_precision" in result

    def test_without_explicit_grades(self):
        retrieved = ["a", "b", "c"]
        relevant = {"a", "c"}
        result = compute_retrieval_metrics(retrieved, relevant, k=3)
        assert result["precision@3"] == pytest.approx(2.0 / 3.0)
        assert result["recall@3"] == pytest.approx(1.0)
        assert result["mrr"] == pytest.approx(1.0)
        assert result["hit@3"] == 1.0

    def test_with_explicit_grades(self):
        retrieved = ["a", "b"]
        relevant = {"a"}
        grades = {"a": 3, "b": 0}
        result = compute_retrieval_metrics(retrieved, relevant, relevance_grades=grades, k=2)
        assert result["precision@2"] == pytest.approx(0.5)
        assert result["ndcg@2"] > 0.0


# ---------------------------------------------------------------------------
# aggregate_metrics
# ---------------------------------------------------------------------------


class TestAggregateMetrics:
    def test_average_across_queries(self):
        metrics = [
            {"precision@10": 0.6, "mrr": 1.0},
            {"precision@10": 0.8, "mrr": 0.5},
            {"precision@10": 0.5, "mrr": 0.0},
        ]
        result = aggregate_metrics(metrics)
        assert result["precision@10"] == pytest.approx((0.6 + 0.8 + 0.5) / 3)
        assert result["mrr"] == pytest.approx(0.5)

    def test_empty_list(self):
        assert aggregate_metrics([]) == {}


# ---------------------------------------------------------------------------
# aggregate_by_slice
# ---------------------------------------------------------------------------


class TestAggregateBySlice:
    def test_groups_correctly(self):
        metrics = [
            {"precision@10": 0.8},
            {"precision@10": 0.6},
            {"precision@10": 0.4},
        ]
        qtypes = ["simple-qa", "table", "simple-qa"]
        result = aggregate_by_slice(metrics, qtypes)
        assert result["simple-qa"]["precision@10"] == pytest.approx(0.6)
        assert result["table"]["precision@10"] == pytest.approx(0.6)

    def test_single_item_slice(self):
        metrics = [{"mrr": 0.5}]
        qtypes = ["single"]
        result = aggregate_by_slice(metrics, qtypes)
        assert result["single"]["mrr"] == pytest.approx(0.5)
