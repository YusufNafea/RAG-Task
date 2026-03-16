"""
In-memory LRU cache for query results.
Avoids re-running embedding + FAISS search for repeated questions.
TTL is configurable via settings.
"""
import time
import hashlib
from typing import Any, Optional, Dict, Tuple
from cachetools import TTLCache
from loguru import logger
from app.core.config import get_settings

settings = get_settings()

_cache: TTLCache = TTLCache(
    maxsize=settings.cache_max_size,
    ttl=settings.cache_ttl,
)

_stats = {"hits": 0, "misses": 0}


def _make_key(query: str, top_k: int, language: Optional[str]) -> str:
    raw = f"{query.lower().strip()}|{top_k}|{language or 'any'}"
    return hashlib.md5(raw.encode()).hexdigest()


def get_cached(query: str, top_k: int, language: Optional[str] = None) -> Optional[Any]:
    key = _make_key(query, top_k, language)
    result = _cache.get(key)
    if result is not None:
        _stats["hits"] += 1
        logger.debug(f"Cache HIT for query: {query[:60]}")
        return result
    _stats["misses"] += 1
    return None


def set_cached(query: str, top_k: int, result: Any, language: Optional[str] = None):
    key = _make_key(query, top_k, language)
    _cache[key] = result
    logger.debug(f"Cache SET for query: {query[:60]}")


def get_cache_stats() -> Dict[str, Any]:
    total = _stats["hits"] + _stats["misses"]
    hit_rate = _stats["hits"] / total if total else 0.0
    return {
        "hits": _stats["hits"],
        "misses": _stats["misses"],
        "hit_rate": round(hit_rate, 3),
        "cache_size": len(_cache),
        "max_size": _cache.maxsize,
        "ttl_seconds": _cache.ttl,
    }


def clear_cache():
    _cache.clear()
    _stats["hits"] = 0
    _stats["misses"] = 0
    logger.info("Cache cleared.")
