"""
FAISS-based retrieval service.

Loads the pre-built index and chunk metadata at startup (from the
one-time processing script). All subsequent queries hit the in-memory
index — no re-processing needed.
"""
import json
import time
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple

import faiss
import numpy as np
from loguru import logger

from app.core.config import get_settings
from app.services.embedding_service import encode_query
from app.models.schemas import SourceDocument

settings = get_settings()

# Module-level singletons loaded once at startup
_index: Optional[faiss.Index] = None
_chunks: List[Dict[str, Any]] = []
_metadata: Dict[str, Any] = {}


def load_index() -> bool:
    """Load FAISS index + chunks into memory. Called once at app startup."""
    global _index, _chunks, _metadata

    faiss_path = Path(settings.faiss_index_path)
    chunks_path = Path(settings.chunks_path)
    meta_path = Path(settings.metadata_path)

    if not faiss_path.exists():
        logger.error(
            f"FAISS index not found at {faiss_path}. "
            "Run: python scripts/process_dataset.py"
        )
        return False

    logger.info(f"Loading FAISS index from {faiss_path} ...")
    t0 = time.time()
    _index = faiss.read_index(str(faiss_path))
    logger.success(f"FAISS index loaded: {_index.ntotal} vectors in {time.time()-t0:.2f}s")

    logger.info(f"Loading chunks from {chunks_path} ...")
    with open(chunks_path, "r", encoding="utf-8") as f:
        _chunks = json.load(f)
    logger.success(f"Loaded {len(_chunks)} chunks")

    if meta_path.exists():
        with open(meta_path) as f:
            _metadata = json.load(f)

    return True


def is_loaded() -> bool:
    return _index is not None and len(_chunks) > 0


def get_stats() -> Dict[str, Any]:
    return {
        "index_loaded": is_loaded(),
        "total_chunks": len(_chunks),
        **_metadata,
    }


def retrieve(
    query: str,
    top_k: int = 5,
    threshold: float = 0.0,
    domain_filter: Optional[str] = None,
) -> Tuple[List[SourceDocument], List[float]]:
    """
    Retrieve top_k most similar chunks for the given query.
    Returns (list[SourceDocument], list[float_scores]).
    """
    if not is_loaded():
        raise RuntimeError("Index not loaded. Call load_index() first.")

    query_vec = encode_query(query)
    # Search more than needed to allow post-filtering
    search_k = min(top_k * 4, len(_chunks))
    scores, indices = _index.search(query_vec, search_k)

    results: List[SourceDocument] = []
    raw_scores: List[float] = []

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or float(score) < threshold:
            continue

        chunk = _chunks[idx]

        # Optional domain filter
        if domain_filter and chunk.get("domain") != domain_filter:
            continue

        results.append(
            SourceDocument(
                chunk_id=chunk["chunk_id"],
                text=chunk["text"],
                score=float(score),
                domain=chunk.get("domain"),
                question_type=chunk.get("question_type"),
                source_question=chunk.get("source_question"),
            )
        )
        raw_scores.append(float(score))

        if len(results) >= top_k:
            break

    return results, raw_scores
