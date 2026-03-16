"""
LLM generation service — Groq integration with smart prompting.

Strategy:
- Use retrieved context as the PRIMARY source
- If context is weak or missing, fall back to general knowledge
- Never refuse answerable questions just because context is thin
- Always reply in the SAME language as the question
"""
import time
from typing import List, Optional, Tuple, Dict

from loguru import logger

from app.core.config import get_settings
from app.models.schemas import SourceDocument

settings = get_settings()

# ── Prompts ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful and knowledgeable AI assistant.

Your job is to answer the user's question as accurately and clearly as possible.

Rules:
1. ALWAYS reply in the SAME language the user used to ask the question. If the question is in Arabic, answer in Arabic. If in French, answer in French. Never switch languages.
2. If the provided context documents contain relevant information, use them as your PRIMARY source.
3. If the context is only partially relevant, combine it with your general knowledge to give the best answer.
4. If the context is completely irrelevant, answer from your general knowledge directly — do NOT say "the context does not contain...". Just answer.
5. Always give a direct, helpful answer. Never refuse a question you can answer.
6. Keep answers concise and well-structured. Use bullet points when listing multiple items.
7. If the question is a greeting or small talk, respond naturally and warmly in the same language.
8. If the question is genuinely unanswerable (e.g. asks for private info, future events), say so briefly in the same language."""

RAG_PROMPT_TEMPLATE = """Here are some relevant documents that may help answer the question:

{context}

---
Question: {question}

IMPORTANT: Reply in the same language as the question above ({lang_instruction}).
Answer clearly and helpfully. Use the documents if relevant, otherwise use your general knowledge."""

SIMPLE_PROMPT_TEMPLATE = """Question: {question}

IMPORTANT: Reply in the same language as the question above ({lang_instruction}).
Answer the question clearly and helpfully."""

LANGUAGE_NAMES = {
    "ar": "Arabic — respond entirely in Arabic",
    "fr": "French — respond entirely in French",
    "de": "German — respond entirely in German",
    "es": "Spanish — respond entirely in Spanish",
    "zh": "Chinese — respond entirely in Chinese",
    "tr": "Turkish — respond entirely in Turkish",
    "pt": "Portuguese — respond entirely in Portuguese",
    "it": "Italian — respond entirely in Italian",
    "ru": "Russian — respond entirely in Russian",
    "ja": "Japanese — respond entirely in Japanese",
    "en": "English — respond entirely in English",
}

FALLBACK_RESPONSE = (
    "I'm sorry, I don't have enough information to answer that question. "
    "Please try asking something else."
)

FALLBACK_RESPONSE_AR = "عذراً، لا أملك معلومات كافية للإجابة على هذا السؤال. يرجى تجربة سؤال آخر."


def _get_lang_instruction(language: str) -> str:
    return LANGUAGE_NAMES.get(language, f"the same language as the question (detected: {language})")


def _build_context(sources: List[SourceDocument], max_chars: int = 3000) -> str:
    parts = []
    total = 0
    for i, src in enumerate(sources, 1):
        if src.score < 0.45:
            continue
        snippet = f"[Document {i}] {src.text}"
        if total + len(snippet) > max_chars:
            break
        parts.append(snippet)
        total += len(snippet)
    return "\n\n".join(parts)


def _has_useful_context(sources: List[SourceDocument]) -> bool:
    return any(s.score >= 0.50 for s in sources)


def _score_response(response: str, sources: List[SourceDocument]) -> float:
    score = 0.6

    if len(response.split()) < 8:
        score -= 0.3
    elif len(response.split()) > 20:
        score += 0.1

    uncertainty = [
        "i don't know", "i cannot", "i'm not sure", "no information",
        "cannot answer", "not possible", "don't have enough",
    ]
    if any(p in response.lower() for p in uncertainty):
        score -= 0.25

    if sources:
        top_score = max(s.score for s in sources)
        score += min(top_score * 0.2, 0.2)

    return max(0.0, min(1.0, score))


def generate_answer(
    question: str,
    sources: List[SourceDocument],
    conversation_history: Optional[List[Dict]] = None,
    language: str = "en",
) -> Tuple[str, float, bool, Dict]:
    """
    Generate an answer using Groq LLM.
    Returns: (answer, confidence, is_fallback, usage_dict)
    """
    lang_instruction = _get_lang_instruction(language)

    messages = []

    # Add recent conversation context
    if conversation_history:
        for turn in conversation_history[-4:]:
            if turn.get("role") in ("user", "assistant"):
                messages.append({"role": turn["role"], "content": turn["content"]})

    # Build prompt — use context if useful, otherwise general knowledge
    if sources and _has_useful_context(sources):
        context = _build_context(sources)
        user_prompt = RAG_PROMPT_TEMPLATE.format(
            context=context,
            question=question,
            lang_instruction=lang_instruction,
        )
    else:
        user_prompt = SIMPLE_PROMPT_TEMPLATE.format(
            question=question,
            lang_instruction=lang_instruction,
        )

    messages.append({"role": "user", "content": user_prompt})

    answer = None
    usage = {}

    if settings.groq_api_key:
        answer, usage = _call_groq(messages)

    # Fallback: extract from best chunk
    if not answer and sources:
        for src in sources:
            if "Answer:" in src.text and src.score >= 0.50:
                parts = src.text.split("Answer:")
                if len(parts) > 1:
                    candidate = parts[1].split("|")[0].strip()
                    if len(candidate) > 10:
                        answer = candidate
                        break

    if not answer:
        return (FALLBACK_RESPONSE_AR if language == "ar" else FALLBACK_RESPONSE), 0.1, True, {}

    confidence  = _score_response(answer, sources)
    is_fallback = confidence < 0.15

    return answer, confidence, is_fallback, usage


def _call_groq(messages: List[Dict]) -> Tuple[Optional[str], Dict]:
    try:
        from groq import Groq
        client = Groq(api_key=settings.groq_api_key)
        response = client.chat.completions.create(
            model=settings.llm_model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}] + messages,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
        text  = response.choices[0].message.content.strip()
        usage = {
            "prompt_tokens":     response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "model":             settings.llm_model,
        }
        return text, usage
    except Exception as e:
        logger.warning(f"Groq API error: {e}")
        return None, {}