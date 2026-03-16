"""
Pydantic schemas for API request/response validation.
"""
from typing import List, Optional, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field


# ── Request schemas ────────────────────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=1000, description="User question")
    session_id: Optional[str] = Field(None, description="Conversation session ID for multi-turn context")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="Number of documents to retrieve")
    language: Optional[str] = Field(None, description="Force response language (e.g. 'ar', 'en')")

    model_config = {"json_schema_extra": {"example": {
        "question": "What is machine learning?",
        "session_id": "abc123",
        "top_k": 5
    }}}


class EvaluationRequest(BaseModel):
    test_cases: List[Dict[str, str]] = Field(
        ...,
        description="List of {question, expected_answer} dicts"
    )
    top_k: int = Field(5, ge=1, le=20)


# ── Response schemas ───────────────────────────────────────────────────────────

class SourceDocument(BaseModel):
    chunk_id: str
    text: str
    score: float
    domain: Optional[str]
    question_type: Optional[str]
    source_question: Optional[str]


class QuestionResponse(BaseModel):
    answer: str
    sources: List[SourceDocument]
    session_id: str
    confidence_score: float
    is_fallback: bool
    detected_language: str
    latency_ms: float
    query_id: Optional[int]


class HealthResponse(BaseModel):
    status: str
    index_loaded: bool
    total_chunks: int
    embedding_model: str
    llm_model: str
    uptime_seconds: float
    version: str = "1.0.0"


class EvaluationMetrics(BaseModel):
    bleu_score: float
    rouge1: float
    rouge2: float
    rougeL: float
    avg_retrieval_precision: float
    avg_retrieval_recall: float
    avg_latency_ms: float
    total_evaluated: int


class EvaluationResponse(BaseModel):
    run_id: str
    metrics: EvaluationMetrics
    per_sample_results: List[Dict[str, Any]]
    timestamp: datetime


class ConversationTurn(BaseModel):
    role: str  # "user" | "assistant"
    content: str
    timestamp: datetime


class ConversationHistory(BaseModel):
    session_id: str
    turns: List[ConversationTurn]
    turn_count: int
