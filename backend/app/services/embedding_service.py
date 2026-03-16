"""
Embedding service – loads the Sentence Transformer model once at startup
and provides encode() for both queries and batch texts.
"""
from typing import List, Union
import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings

settings = get_settings()

_model: SentenceTransformer = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model}")
        _model = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
        logger.success("Embedding model loaded.")
    return _model


def encode_query(text: str) -> np.ndarray:
    """Encode a single query string, return L2-normalised float32 vector."""
    model = get_model()
    vec = model.encode([text], normalize_embeddings=True, convert_to_numpy=True)
    return vec.astype(np.float32)


def encode_texts(texts: List[str], batch_size: int = 64) -> np.ndarray:
    """Encode a list of texts in batches."""
    model = get_model()
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
