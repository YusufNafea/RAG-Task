"""
Evaluation framework for RAG pipeline quality assessment.

Metrics:
- BLEU score (n-gram precision)
- ROUGE-1, ROUGE-2, ROUGE-L (recall-oriented overlap)
- Retrieval precision@K and recall@K (requires ground-truth doc IDs)
- Latency benchmarking
"""
import time
import uuid
from typing import List, Dict, Any, Optional
from loguru import logger

try:
    from rouge_score import rouge_scorer
    HAS_ROUGE = True
except ImportError:
    HAS_ROUGE = False

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    nltk.download("punkt", quiet=True)
    HAS_BLEU = True
except ImportError:
    HAS_BLEU = False


def compute_bleu(reference: str, hypothesis: str) -> float:
    if not HAS_BLEU or not reference or not hypothesis:
        return 0.0
    try:
        ref_tokens = reference.lower().split()
        hyp_tokens = hypothesis.lower().split()
        sf = SmoothingFunction().method1
        return float(sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=sf))
    except Exception:
        return 0.0


def compute_rouge(reference: str, hypothesis: str) -> Dict[str, float]:
    if not HAS_ROUGE or not reference or not hypothesis:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    try:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
        scores = scorer.score(reference, hypothesis)
        return {
            "rouge1": round(scores["rouge1"].fmeasure, 4),
            "rouge2": round(scores["rouge2"].fmeasure, 4),
            "rougeL": round(scores["rougeL"].fmeasure, 4),
        }
    except Exception:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}


def compute_retrieval_metrics(
    retrieved_ids: List[str],
    relevant_ids: List[str],
    k: int,
) -> Dict[str, float]:
    """
    Compute Precision@K and Recall@K.
    retrieved_ids: ranked list of chunk IDs returned by retriever
    relevant_ids: ground-truth relevant chunk IDs
    """
    retrieved_k = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    if not relevant:
        return {"precision_at_k": 0.0, "recall_at_k": 0.0}

    tp = len(retrieved_k & relevant)
    precision = tp / k if k > 0 else 0.0
    recall = tp / len(relevant) if relevant else 0.0

    return {
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
    }


async def run_evaluation(
    test_cases: List[Dict[str, str]],
    rag_pipeline_fn,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Run a full evaluation over a list of test cases.

    test_cases: [{"question": ..., "expected_answer": ...}, ...]
    rag_pipeline_fn: async callable(question, top_k) → QuestionResponse
    """
    run_id = str(uuid.uuid4())[:8]
    results = []
    total_bleu = total_rouge1 = total_rouge2 = total_rougeL = 0.0
    total_precision = total_recall = total_latency = 0.0

    for tc in test_cases:
        question = tc.get("question", "")
        expected = tc.get("expected_answer", "")

        t0 = time.time()
        try:
            response = await rag_pipeline_fn(question, top_k)
            generated = response.answer
            latency = (time.time() - t0) * 1000
            retrieved_ids = [s.chunk_id for s in response.sources]
        except Exception as e:
            logger.warning(f"Evaluation pipeline error for '{question}': {e}")
            generated = ""
            latency = 0.0
            retrieved_ids = []

        bleu = compute_bleu(expected, generated)
        rouge = compute_rouge(expected, generated)

        total_bleu += bleu
        total_rouge1 += rouge["rouge1"]
        total_rouge2 += rouge["rouge2"]
        total_rougeL += rouge["rougeL"]
        total_latency += latency

        results.append({
            "question": question,
            "expected": expected,
            "generated": generated,
            "bleu": round(bleu, 4),
            **rouge,
            "latency_ms": round(latency, 2),
            "retrieved_ids": retrieved_ids,
        })

    n = len(test_cases) or 1
    return {
        "run_id": run_id,
        "metrics": {
            "bleu_score": round(total_bleu / n, 4),
            "rouge1": round(total_rouge1 / n, 4),
            "rouge2": round(total_rouge2 / n, 4),
            "rougeL": round(total_rougeL / n, 4),
            "avg_retrieval_precision": round(total_precision / n, 4),
            "avg_retrieval_recall": round(total_recall / n, 4),
            "avg_latency_ms": round(total_latency / n, 2),
            "total_evaluated": len(test_cases),
        },
        "per_sample_results": results,
    }
