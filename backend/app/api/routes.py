"""
Main Q&A API endpoints.
"""
import time
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from loguru import logger

from app.db.database import get_db
from app.models.schemas import (
    QuestionRequest, QuestionResponse,
    EvaluationRequest, EvaluationResponse,
    HealthResponse, ConversationHistory, ConversationTurn,
    EvaluationMetrics,
)
from app.models.database import QueryRecord, ResponseRecord, Conversation
from app.services import rag_pipeline, retrieval_service, evaluation_service
from app.services.cache_service import get_cache_stats
from app.core.config import get_settings

settings = get_settings()
router = APIRouter()
_start_time = time.time()


# ── POST /ask-question ─────────────────────────────────────────────────────────

@router.post("/ask-question", response_model=QuestionResponse, summary="Ask a question (RAG Q&A)")
async def ask_question(
    request: QuestionRequest,
    db: AsyncSession = Depends(get_db),
):
    """
    Main RAG Q&A endpoint.

    - Processes the user question through the full RAG pipeline
    - Retrieves relevant context from the pre-built FAISS index
    - Generates an LLM-backed answer
    - Supports multi-turn conversations via session_id
    """
    if not retrieval_service.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge index not loaded. Run: python scripts/process_dataset.py first.",
        )

    t0 = time.time()

    response = await rag_pipeline.run_pipeline(
        raw_question=request.question,
        session_id=request.session_id,
        top_k=request.top_k,
        forced_language=request.language,
    )

    # Persist to DB
    try:
        query_record = QueryRecord(
            session_id=response.session_id,
            original_query=request.question,
            processed_query=request.question,
            detected_language=response.detected_language,
            latency_ms=response.latency_ms,
            top_k_used=request.top_k or settings.top_k,
            retrieval_scores=[s.score for s in response.sources],
        )
        db.add(query_record)
        await db.flush()

        resp_record = ResponseRecord(
            query_id=query_record.id,
            answer=response.answer,
            sources=[s.chunk_id for s in response.sources],
            confidence_score=response.confidence_score,
            is_fallback=response.is_fallback,
            llm_model=settings.llm_model,
        )
        db.add(resp_record)
        await db.commit()
        response.query_id = query_record.id
    except Exception as e:
        logger.warning(f"DB write failed (non-fatal): {e}")
        await db.rollback()

    return response


# ── GET /health ────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, summary="System health check")
async def health_check():
    stats = retrieval_service.get_stats()
    return HealthResponse(
        status="ok" if stats["index_loaded"] else "degraded",
        index_loaded=stats["index_loaded"],
        total_chunks=stats.get("total_chunks", 0),
        embedding_model=settings.embedding_model,
        llm_model=settings.llm_model,
        uptime_seconds=round(time.time() - _start_time, 1),
    )


# ── POST /evaluate ─────────────────────────────────────────────────────────────

@router.post("/evaluate", response_model=EvaluationResponse, summary="Evaluate RAG pipeline quality")
async def evaluate(request: EvaluationRequest):
    """
    Run evaluation metrics over a set of test cases.
    Provide a list of {question, expected_answer} pairs.
    """
    async def pipeline_fn(question: str, top_k: int):
        return await rag_pipeline.run_pipeline(question, top_k=top_k)

    result = await evaluation_service.run_evaluation(
        test_cases=request.test_cases,
        rag_pipeline_fn=pipeline_fn,
        top_k=request.top_k,
    )

    return EvaluationResponse(
        run_id=result["run_id"],
        metrics=EvaluationMetrics(**result["metrics"]),
        per_sample_results=result["per_sample_results"],
        timestamp=datetime.utcnow(),
    )


# ── GET /conversation/{session_id} ────────────────────────────────────────────

@router.get("/conversation/{session_id}", response_model=ConversationHistory)
async def get_conversation(session_id: str):
    """Retrieve conversation history for a session."""
    history = rag_pipeline.get_conversation_history(session_id)
    turns = [
        ConversationTurn(role=t["role"], content=t["content"], timestamp=datetime.utcnow())
        for t in history
    ]
    return ConversationHistory(
        session_id=session_id,
        turns=turns,
        turn_count=len(turns),
    )


# ── DELETE /conversation/{session_id} ─────────────────────────────────────────

@router.delete("/conversation/{session_id}", summary="Clear conversation history")
async def clear_conversation(session_id: str):
    rag_pipeline.clear_session(session_id)
    return {"message": f"Conversation {session_id} cleared."}


# ── GET /cache/stats ───────────────────────────────────────────────────────────

@router.get("/cache/stats", summary="Cache performance statistics")
async def cache_stats():
    return get_cache_stats()
