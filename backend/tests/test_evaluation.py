"""
Unit tests for evaluation metrics.
"""
import pytest
from app.services.evaluation_service import (
    compute_bleu,
    compute_rouge,
    compute_retrieval_metrics,
)


def test_bleu_identical():
    score = compute_bleu("the cat sat on the mat", "the cat sat on the mat")
    assert score > 0.9


def test_bleu_empty():
    score = compute_bleu("", "something")
    assert score == 0.0


def test_bleu_different():
    score = compute_bleu("the cat sat on the mat", "completely different sentence here")
    assert score < 0.5


def test_rouge_identical():
    scores = compute_rouge("the quick brown fox", "the quick brown fox")
    assert scores["rouge1"] > 0.9
    assert scores["rougeL"] > 0.9


def test_rouge_empty():
    scores = compute_rouge("", "something")
    assert scores["rouge1"] == 0.0


def test_retrieval_precision_perfect():
    metrics = compute_retrieval_metrics(["a", "b", "c"], ["a", "b", "c"], k=3)
    assert metrics["precision_at_k"] == 1.0
    assert metrics["recall_at_k"] == 1.0


def test_retrieval_precision_none():
    metrics = compute_retrieval_metrics(["x", "y", "z"], ["a", "b", "c"], k=3)
    assert metrics["precision_at_k"] == 0.0
    assert metrics["recall_at_k"] == 0.0


def test_retrieval_precision_partial():
    metrics = compute_retrieval_metrics(["a", "x", "y"], ["a", "b", "c"], k=3)
    assert metrics["precision_at_k"] == pytest.approx(1 / 3, abs=0.01)
    assert metrics["recall_at_k"] == pytest.approx(1 / 3, abs=0.01)
