"""
Main RAG pipeline — orchestrates all services for a single request.

Flow:
  raw query
    → query_service.process_query()      # clean, expand, detect lang
    → cache_service.get_cached()         # early return if cached
    → greeting shortcut                  # handle small talk immediately
    → retrieval_service.retrieve()       # FAISS search
    → llm_service.generate_answer()      # Groq LLM (with general-knowledge fallback)
    → cache_service.set_cached()
    → QuestionResponse
"""
import time
import uuid
from typing import List, Optional, Dict

from loguru import logger

from app.core.config import get_settings
from app.models.schemas import QuestionResponse, SourceDocument
from app.services import (
    query_service,
    retrieval_service,
    llm_service,
    cache_service,
)

settings = get_settings()

# In-memory conversation store  {session_id: [{"role": ..., "content": ...}]}
_conversations: Dict[str, List[Dict]] = {}


def _get_or_create_session(session_id: Optional[str]) -> str:
    if not session_id:
        session_id = str(uuid.uuid4())[:12]
    if session_id not in _conversations:
        _conversations[session_id] = []
    return session_id


def _get_history(session_id: str) -> List[Dict]:
    return _conversations.get(session_id, [])


def _append_turn(session_id: str, role: str, content: str):
    if session_id not in _conversations:
        _conversations[session_id] = []
    _conversations[session_id].append({"role": role, "content": content})
    # Keep last 20 turns
    _conversations[session_id] = _conversations[session_id][-20:]


async def run_pipeline(
    raw_question: str,
    session_id: Optional[str] = None,
    top_k: Optional[int] = None,
    forced_language: Optional[str] = None,
) -> QuestionResponse:
    t_start    = time.time()
    top_k      = top_k or settings.top_k
    session_id = _get_or_create_session(session_id)
    history    = _get_history(session_id)

    # ── 1. Query processing ────────────────────────────────────────────────────
    processed = query_service.process_query(raw_question, history=history, expand=True)
    language  = forced_language or processed["language"]
    logger.debug(f"intent={processed['intent']}  lang={language}  query={processed['normalized'][:60]}")

    # ── 2. Cache check ─────────────────────────────────────────────────────────
    cached = cache_service.get_cached(processed["normalized"], top_k, language)
    if cached:
        cached.session_id = session_id
        cached.latency_ms = round((time.time() - t_start) * 1000, 2)
        return cached

    # ── 3. Greeting / small-talk shortcut ──────────────────────────────────────
    if processed["intent"] == "greeting":
        answer = "Hello! I'm Nexus, your AI assistant. Ask me anything — I'll search my knowledge base and answer as best I can."
        _append_turn(session_id, "user", raw_question)
        _append_turn(session_id, "assistant", answer)
        return QuestionResponse(
            answer=answer,
            sources=[],
            session_id=session_id,
            confidence_score=1.0,
            is_fallback=False,
            detected_language=language,
            latency_ms=round((time.time() - t_start) * 1000, 2),
            query_id=None,
        )

    # ── 4. Retrieval ───────────────────────────────────────────────────────────
    all_sources: List[SourceDocument] = []
    seen_ids: set = set()

    for q_variant in processed["expanded"][:3]:
        try:
            sources, _ = retrieval_service.retrieve(
                q_variant,
                top_k=top_k,
                threshold=settings.similarity_threshold,
            )
            for src in sources:
                if src.chunk_id not in seen_ids:
                    all_sources.append(src)
                    seen_ids.add(src.chunk_id)
        except Exception as e:
            logger.warning(f"Retrieval error for variant '{q_variant}': {e}")

    # Re-rank by score and trim
    all_sources.sort(key=lambda s: s.score, reverse=True)
    all_sources = all_sources[:top_k]

    top_score = f"{all_sources[0].score:.3f}" if all_sources else "0"
    logger.debug(f"Retrieved {len(all_sources)} sources, top score={top_score}")

    # ── 5. LLM generation ──────────────────────────────────────────────────────
    answer, confidence, is_fallback, usage = llm_service.generate_answer(
        question=processed["normalized"],
        sources=all_sources,
        conversation_history=history,
        language=language,
    )

    # ── 6. Update conversation history ────────────────────────────────────────
    _append_turn(session_id, "user", raw_question)
    _append_turn(session_id, "assistant", answer)

    latency = round((time.time() - t_start) * 1000, 2)

    # ── 7. Build response ──────────────────────────────────────────────────────
    response = QuestionResponse(
        answer=answer,
        sources=all_sources,
        session_id=session_id,
        confidence_score=round(confidence, 3),
        is_fallback=is_fallback,
        detected_language=language,
        latency_ms=latency,
        query_id=None,
    )

    # ── 8. Cache if confident ──────────────────────────────────────────────────
    if not is_fallback:
        cache_service.set_cached(processed["normalized"], top_k, response, language)

    logger.info(
        f"Pipeline done | {latency}ms | sources={len(all_sources)} | "
        f"confidence={confidence:.2f} | session={session_id}"
    )
    return response


def get_conversation_history(session_id: str) -> List[Dict]:
    return _get_history(session_id)


def clear_session(session_id: str):
    if session_id in _conversations:
        del _conversations[session_id]