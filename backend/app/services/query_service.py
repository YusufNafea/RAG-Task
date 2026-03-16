"""
Query processing and enhancement service.

Handles:
- Query cleaning / normalization
- Language detection
- Query expansion (synonym injection, question reformulation)
- Multi-turn context integration
"""
import re
from typing import List, Dict, Optional, Tuple

from loguru import logger

# Optional: langdetect for language identification
try:
    from langdetect import detect as langdetect_detect
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False

# Simple synonym map for English query expansion
EXPANSION_SYNONYMS: Dict[str, List[str]] = {
    "define": ["explain", "describe", "what is"],
    "cause": ["reason", "why", "origin"],
    "effect": ["result", "impact", "consequence"],
    "discover": ["find", "invent", "identify"],
    "large": ["big", "huge", "great"],
    "small": ["tiny", "little", "minor"],
    "location": ["place", "country", "city", "where"],
    "year": ["date", "time", "when"],
    "person": ["who", "individual", "human"],
}

# Common question reformulations
REFORMULATION_TEMPLATES = [
    "{query}",
    "What is {core}?",
    "Explain {core}",
    "Tell me about {core}",
]


def detect_language(text: str) -> str:
    """Detect query language; returns ISO 639-1 code, defaults to 'en'."""
    if not HAS_LANGDETECT:
        return "en"
    try:
        lang = langdetect_detect(text)
        return lang
    except Exception:
        return "en"


def normalize_query(query: str) -> str:
    """
    Clean and normalize query text:
    - Strip leading/trailing whitespace
    - Collapse multiple spaces
    - Remove special characters (keep alphanumeric, spaces, basic punctuation)
    - Lowercase (for matching, not for display)
    """
    query = query.strip()
    query = re.sub(r"\s+", " ", query)
    query = re.sub(r"[^\w\s?.!,'-]", "", query)
    # Keep original casing for the display version, lowercase is internal
    return query


def expand_query(query: str, max_expansions: int = 3) -> List[str]:
    """
    Generate expanded query variants to improve retrieval recall.
    Uses simple synonym substitution and light reformulations.
    Returns list of unique query variants (original first).
    """
    variants = [query]
    query_lower = query.lower()

    # Synonym expansion
    for word, synonyms in EXPANSION_SYNONYMS.items():
        if word in query_lower:
            for syn in synonyms[:2]:
                variant = re.sub(re.escape(word), syn, query_lower, flags=re.IGNORECASE)
                if variant not in variants:
                    variants.append(variant)
                    if len(variants) >= max_expansions + 1:
                        break

    # Extract core noun phrase (naive: everything after question word)
    core_match = re.match(
        r"^(?:what|who|where|when|why|how|which)\s+(?:is|are|was|were|do|does|did)?\s*(.+?)[?.]?$",
        query_lower,
    )
    if core_match:
        core = core_match.group(1).strip()
        direct = f"{core}"
        if direct not in variants:
            variants.append(direct)

    return variants[: max_expansions + 1]


def integrate_conversation_context(
    query: str,
    history: List[Dict[str, str]],
    max_turns: int = 3,
) -> str:
    """
    Inject recent conversation turns into the query string so that
    follow-up questions can be resolved with full context.

    E.g. "What year did he die?" → "What year did Albert Einstein die?"
    """
    if not history:
        return query

    # Take last N turns
    recent = history[-(max_turns * 2):]  # each turn is user+assistant = 2 items
    context_parts = []
    for turn in recent:
        role = turn.get("role", "")
        content = turn.get("content", "")[:200]  # truncate long turns
        if role in ("user", "assistant") and content:
            context_parts.append(f"{role.capitalize()}: {content}")

    if not context_parts:
        return query

    context_str = " | ".join(context_parts)
    return f"[Context: {context_str}] Current question: {query}"


def classify_query_intent(query: str) -> str:
    """
    Simple rule-based intent classification.
    Used for routing and response templating.
    """
    q = query.lower().strip()
    if re.match(r"^(hi|hello|hey|greetings|good\s)", q):
        return "greeting"
    if re.match(r"^(what|who|where|when|which)\s", q):
        return "factoid"
    if re.match(r"^how (to|do|does|can)\s", q):
        return "how_to"
    if re.match(r"^why\s", q):
        return "causal"
    if re.match(r"^(is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\s", q):
        return "yes_no"
    if any(kw in q for kw in ["difference", "compare", "vs", "versus", "better"]):
        return "comparison"
    return "open_ended"


def process_query(
    raw_query: str,
    history: Optional[List[Dict[str, str]]] = None,
    expand: bool = True,
) -> Dict:
    """
    Full query processing pipeline.
    Returns a dict with all processed variants and metadata.
    """
    # 1. Normalize
    clean = normalize_query(raw_query)

    # 2. Detect language
    language = detect_language(clean)

    # 3. Intent classification
    intent = classify_query_intent(clean)

    # 4. Context integration
    contextual = clean
    if history:
        contextual = integrate_conversation_context(clean, history)

    # 5. Query expansion
    expanded = [contextual]
    if expand and intent != "greeting":
        expanded = expand_query(contextual)

    return {
        "original": raw_query,
        "normalized": clean,
        "contextual": contextual,
        "expanded": expanded,
        "language": language,
        "intent": intent,
        "primary_query": contextual,  # used for embedding
    }
