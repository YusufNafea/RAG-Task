"""
SQLAlchemy ORM models for persistence layer.
Tracks queries, responses, conversations, and analytics.
"""
from datetime import datetime
from sqlalchemy import (
    Column, Integer, String, Text, Float, Boolean,
    DateTime, ForeignKey, JSON
)
from sqlalchemy.orm import relationship
from app.db.base import Base  # ← import from shared base, not self


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), unique=True, index=True, nullable=False)
    language = Column(String(10), default="en")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    turn_count = Column(Integer, default=0)
    is_active = Column(Boolean, default=True)

    queries = relationship("QueryRecord", back_populates="conversation", cascade="all, delete-orphan")


class QueryRecord(Base):
    __tablename__ = "query_records"

    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=True)
    session_id = Column(String(64), index=True)
    original_query = Column(Text, nullable=False)
    processed_query = Column(Text)
    expanded_queries = Column(JSON)
    detected_language = Column(String(10))
    query_type = Column(String(50))
    timestamp = Column(DateTime, default=datetime.utcnow)
    latency_ms = Column(Float)
    top_k_used = Column(Integer)
    retrieval_scores = Column(JSON)

    conversation = relationship("Conversation", back_populates="queries")
    response = relationship("ResponseRecord", back_populates="query", uselist=False, cascade="all, delete-orphan")


class ResponseRecord(Base):
    __tablename__ = "response_records"

    id = Column(Integer, primary_key=True, index=True)
    query_id = Column(Integer, ForeignKey("query_records.id"), nullable=False)
    answer = Column(Text, nullable=False)
    sources = Column(JSON)
    confidence_score = Column(Float)
    is_fallback = Column(Boolean, default=False)
    llm_model = Column(String(100))
    prompt_tokens = Column(Integer)
    completion_tokens = Column(Integer)
    timestamp = Column(DateTime, default=datetime.utcnow)

    query = relationship("QueryRecord", back_populates="response")


class EvaluationRecord(Base):
    __tablename__ = "evaluation_records"

    id = Column(Integer, primary_key=True, index=True)
    run_id = Column(String(64), index=True)
    query = Column(Text)
    expected_answer = Column(Text)
    generated_answer = Column(Text)
    bleu_score = Column(Float)
    rouge1_score = Column(Float)
    rouge2_score = Column(Float)
    rougeL_score = Column(Float)
    retrieval_precision = Column(Float)
    retrieval_recall = Column(Float)
    latency_ms = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)


class SystemMetrics(Base):
    __tablename__ = "system_metrics"

    id = Column(Integer, primary_key=True, index=True)
    metric_name = Column(String(100), index=True)
    metric_value = Column(Float)
    extra_metadata = Column(JSON)
    recorded_at = Column(DateTime, default=datetime.utcnow)
