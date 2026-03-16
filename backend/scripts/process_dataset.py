"""
One-time dataset processing pipeline.
Run this ONCE before starting the server:
    python scripts/process_dataset.py

What it does:
1. Downloads the Natural Questions dataset directly via HTTP
   - No Kaggle account or API key required
   - Dataset: https://www.kaggle.com/datasets/frankossai/natural-questions-dataset
2. Extracts & cleans QA pairs
3. Chunks text with overlap
4. Enriches metadata (domain, question type, difficulty)
5. Generates multilingual embeddings (Sentence Transformers)
6. Builds & saves FAISS index
7. Saves processed chunks & metadata JSON

Subsequent server runs load the pre-built index instantly -- no reprocessing.
"""
import io
import os
import sys
import json
import time
import hashlib
import re
import zipfile
import argparse
import urllib.request
import urllib.error
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from tqdm import tqdm
from loguru import logger

# Add backend root to Python path
sys.path.insert(0, str(Path(__file__).parent.parent))
from app.core.config import get_settings

settings = get_settings()

# ── Dataset URLs ───────────────────────────────────────────────────────────────
# Kaggle's public dataset download API -- no credentials needed for public datasets
KAGGLE_DATASET_SLUG = "frankossai/natural-questions-dataset"
KAGGLE_DOWNLOAD_URL = (
    f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET_SLUG}"
)

# ── Domain / type mappings ─────────────────────────────────────────────────────
DOMAIN_KEYWORDS: Dict[str, List[str]] = {
    "science":     ["biology", "chemistry", "physics", "astronomy", "medicine", "disease", "atom", "cell", "organism"],
    "history":     ["war", "century", "ancient", "empire", "revolution", "dynasty", "historical", "founded", "battle"],
    "geography":   ["country", "capital", "continent", "ocean", "river", "mountain", "city", "located", "region"],
    "technology":  ["computer", "software", "internet", "programming", "algorithm", "data", "digital", "network"],
    "sports":      ["player", "team", "game", "championship", "olympic", "scored", "won", "tournament", "league"],
    "arts":        ["film", "movie", "song", "artist", "music", "book", "author", "novel", "award", "actor"],
    "politics":    ["president", "government", "law", "election", "senator", "congress", "policy", "constitution"],
    "mathematics": ["equation", "theorem", "formula", "calculate", "number", "geometry", "algebra"],
}

QUESTION_TYPE_PATTERNS: Dict[str, List[str]] = {
    "factoid":    [r"^(what|who|where|when|which)\s"],
    "definition": [r"^what (is|are|does|do)\s", r"define\s", r"meaning of\s"],
    "how_to":     [r"^how (to|do|does|can|did)\s"],
    "yes_no":     [r"^(is|are|was|were|do|does|did|has|have|had|can|could|will|would|should)\s"],
    "comparison": [r"(difference|compare|vs|versus|contrast)\s"],
    "causal":     [r"^why\s", r"reason for\s", r"cause of\s"],
    "quantity":   [r"^how (many|much|long|old|far|often)\s"],
}


# ── Text utilities ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """Strip HTML tags, wikitext markup, and collapse whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\[\[.*?\]\]", lambda m: m.group(0).split("|")[-1].rstrip("]]"), text)
    text = re.sub(r"\{\{.*?\}\}", " ", text)
    text = re.sub(r"'''?", "", text)
    text = re.sub(r"=+\s.*?\s=+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def detect_question_type(question: str) -> str:
    q = question.lower().strip()
    for qtype, patterns in QUESTION_TYPE_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, q):
                return qtype
    return "other"


def detect_domain(text: str) -> str:
    text_lower = text.lower()
    scores = {d: sum(1 for kw in kws if kw in text_lower) for d, kws in DOMAIN_KEYWORDS.items()}
    best = max(scores, key=lambda d: scores[d])
    return best if scores[best] > 0 else "general"


def estimate_difficulty(question: str, answer: str) -> str:
    q_words = len(question.split())
    a_words = len(answer.split())
    if q_words <= 8 and a_words <= 15:
        return "easy"
    if q_words <= 15 and a_words <= 50:
        return "medium"
    return "hard"


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64, min_length: int = 50) -> List[str]:
    """Split text into overlapping word-based chunks."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text] if len(words) >= min_length else []
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk = " ".join(words[start:end])
        if len(chunk.split()) >= min_length:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


# ── Dataset download ───────────────────────────────────────────────────────────

def download_dataset(output_dir: Path) -> bool:
    """
    Download the Natural Questions dataset directly from Kaggle's public API.

    Kaggle's /api/v1/datasets/download/<owner>/<dataset> endpoint serves a ZIP
    for publicly listed datasets with no account or API key needed.

    If Kaggle requires login (HTTP 401/403), clear manual instructions are shown.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    zip_path = output_dir / "natural-questions-dataset.zip"

    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; RAGBot/1.0)",
        "Accept": "application/zip,application/octet-stream,*/*",
    }

    logger.info(f"Downloading from: {KAGGLE_DOWNLOAD_URL}")
    logger.info("This may take a minute (the dataset is ~50 MB) ...")

    try:
        req = urllib.request.Request(KAGGLE_DOWNLOAD_URL, headers=headers)
        with urllib.request.urlopen(req, timeout=120) as response:
            total = int(response.headers.get("Content-Length", 0))
            chunk_size = 65536
            downloaded = 0
            with open(zip_path, "wb") as f:
                while True:
                    data = response.read(chunk_size)
                    if not data:
                        break
                    f.write(data)
                    downloaded += len(data)
                    if total:
                        pct = downloaded / total * 100
                        print(
                            f"\r  {pct:5.1f}%  "
                            f"({downloaded/1_048_576:.1f} / {total/1_048_576:.1f} MB)",
                            end="", flush=True,
                        )
                    else:
                        print(f"\r  {downloaded/1_048_576:.1f} MB", end="", flush=True)
        print()  # newline after progress line

    except urllib.error.HTTPError as e:
        print()
        if e.code in (401, 403):
            logger.warning(f"Kaggle returned HTTP {e.code} -- dataset may require login.")
        else:
            logger.error(f"HTTP {e.code}: {e.reason}")
        _print_manual_instructions(output_dir)
        return False

    except Exception as e:
        print()
        logger.error(f"Download error: {e}")
        _print_manual_instructions(output_dir)
        return False

    # Unzip the downloaded archive
    logger.info(f"Extracting {zip_path.name} ...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(output_dir)
        zip_path.unlink()
        logger.success(f"Extracted to {output_dir}")
        return True

    except zipfile.BadZipFile:
        logger.error("Downloaded file is not a valid ZIP (Kaggle may require login).")
        zip_path.unlink(missing_ok=True)
        _print_manual_instructions(output_dir)
        return False


def _print_manual_instructions(output_dir: Path):
    """Print clear manual download instructions."""
    logger.warning(
        "\n"
        "============================================================\n"
        "  Automatic download failed -- manual download required\n"
        "============================================================\n"
        "  1. Open in your browser:\n"
        "     https://www.kaggle.com/datasets/frankossai/natural-questions-dataset\n"
        "  2. Click 'Download' (top-right of the page)\n"
        f"  3. Extract the CSV file into:\n"
        f"     {output_dir.resolve()}/\n"
        "  4. Re-run this script with:\n"
        "       python scripts/process_dataset.py --skip-download\n"
        "============================================================"
    )


# ── Dataset loading ────────────────────────────────────────────────────────────

def load_dataset_from_dir(data_dir: Path, max_rows: int) -> pd.DataFrame:
    """Load the first CSV/JSON/JSONL file found in data_dir."""
    for pattern in ["*.csv", "*.json", "*.jsonl"]:
        files = sorted(data_dir.glob(pattern))
        if files:
            f = files[0]
            logger.info(f"Loading: {f.name}  (max_rows={max_rows})")
            if pattern == "*.csv":
                return pd.read_csv(f, nrows=max_rows)
            df = pd.read_json(f, lines=(pattern == "*.jsonl"))
            return df.head(max_rows)

    raise FileNotFoundError(
        f"No CSV/JSON dataset file found in {data_dir}\n"
        "  Please download the dataset from:\n"
        "    https://www.kaggle.com/datasets/frankossai/natural-questions-dataset\n"
        f"  and place the CSV in:  {data_dir.resolve()}/"
    )


def normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names to: question, short_answer, long_answer."""
    df.columns = [c.lower().strip().replace(" ", "_") for c in df.columns]
    logger.debug(f"Dataset columns: {list(df.columns)}")

    for col in ["question_text", "question", "query", "input"]:
        if col in df.columns:
            df = df.rename(columns={col: "question"})
            break

    for col in ["short_answers", "short_answer", "answer", "output", "target"]:
        if col in df.columns:
            df = df.rename(columns={col: "short_answer"})
            break

    for col in ["long_answer_candidate", "long_answer", "context", "passage", "document_text"]:
        if col in df.columns:
            df = df.rename(columns={col: "long_answer"})
            break

    if "question" not in df.columns:
        raise ValueError(f"Cannot identify question column. Available: {list(df.columns)}")
    if "short_answer" not in df.columns:
        df["short_answer"] = ""
    if "long_answer" not in df.columns:
        df["long_answer"] = ""

    return df[["question", "short_answer", "long_answer"]].copy()


# ── Processing pipeline ────────────────────────────────────────────────────────

def process_rows(df: pd.DataFrame, chunk_size: int, chunk_overlap: int, min_length: int) -> List[Dict]:
    """Convert QA dataframe into enriched text chunks with metadata."""
    chunks = []
    skipped = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing rows"):
        question  = clean_text(str(row.get("question", ""))).strip()
        short_ans = clean_text(str(row.get("short_answer", ""))).strip()
        long_ans  = clean_text(str(row.get("long_answer",  ""))).strip()

        if not question or len(question) < 5:
            skipped += 1
            continue

        combined_parts = [f"Question: {question}"]
        if short_ans and short_ans.lower() not in ("nan", "none", ""):
            combined_parts.append(f"Answer: {short_ans}")
        if long_ans and long_ans.lower() not in ("nan", "none", "") and len(long_ans) > len(short_ans):
            combined_parts.append(f"Context: {long_ans}")
        combined_text = " | ".join(combined_parts)

        q_type     = detect_question_type(question)
        domain     = detect_domain(question + " " + short_ans)
        difficulty = estimate_difficulty(question, short_ans or long_ans)

        text_chunks = chunk_text(combined_text, chunk_size, chunk_overlap, min_length)
        if not text_chunks:
            text_chunks = [combined_text] if len(combined_text.split()) >= 10 else []

        for i, chunk_val in enumerate(text_chunks):
            chunk_id = hashlib.md5(f"{question}{i}".encode()).hexdigest()[:16]
            chunks.append({
                "chunk_id":        chunk_id,
                "text":            chunk_val,
                "source_question": question,
                "short_answer":    short_ans,
                "question_type":   q_type,
                "domain":          domain,
                "difficulty":      difficulty,
                "chunk_index":     i,
                "total_chunks":    len(text_chunks),
            })

    logger.info(f"Generated {len(chunks)} chunks  ({skipped} rows skipped)")
    return chunks


def build_faiss_index(chunks: List[Dict], model_name: str, device: str, batch_size: int):
    """Embed all chunks and build a FAISS IndexFlatIP (cosine via normalised vectors)."""
    try:
        import faiss
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        logger.error(f"Missing dependency: {e}. Run: pip install faiss-cpu sentence-transformers")
        raise

    logger.info(f"Loading embedding model: {model_name}  (device={device})")
    model = SentenceTransformer(model_name, device=device)

    texts = [c["text"] for c in chunks]
    logger.info(f"Encoding {len(texts)} chunks in batches of {batch_size} ...")
    t0 = time.time()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,  # cosine similarity via inner product
    ).astype(np.float32)

    logger.success(f"Encoded in {time.time()-t0:.1f}s  shape={embeddings.shape}")

    dim   = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    logger.success(f"FAISS index: {index.ntotal} vectors  dim={dim}")

    return index, embeddings


# ── Entry point ────────────────────────────────────────────────────────────────

def main(args):
    raw_dir       = Path("data/raw")
    processed_dir = Path("data/processed")
    index_dir     = Path("data/index")
    for d in [raw_dir, processed_dir, index_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # ── Step 1: Download dataset ──────────────────────────────────────────────
    if args.skip_download:
        logger.info("Skipping download (--skip-download flag set)")
    else:
        ok = download_dataset(raw_dir)
        if not ok:
            existing = list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.json"))
            if not existing:
                logger.error("No dataset files in data/raw/. Cannot continue.")
                sys.exit(1)
            logger.warning("Using existing files already in data/raw/")

    # ── Step 2: Load & normalize ──────────────────────────────────────────────
    logger.info("Loading dataset ...")
    df = load_dataset_from_dir(raw_dir, settings.dataset_max_rows)
    logger.info(f"Raw shape: {df.shape}")

    df = normalize_dataframe(df)
    df = df.dropna(subset=["question"])
    df["short_answer"] = df["short_answer"].fillna("")
    df["long_answer"]  = df["long_answer"].fillna("")
    df = df[df["question"].str.strip().str.len() > 5].reset_index(drop=True)
    logger.info(f"Clean rows: {len(df)}")

    df.to_csv(processed_dir / "cleaned_dataset.csv", index=False)
    logger.success(f"Saved cleaned CSV -> {processed_dir / 'cleaned_dataset.csv'}")

    # ── Step 3: Chunk & enrich ────────────────────────────────────────────────
    logger.info("Chunking and enriching text ...")
    chunks = process_rows(
        df,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        min_length=settings.min_chunk_length,
    )

    chunks_path = Path(settings.chunks_path)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.success(f"Saved {len(chunks)} chunks -> {chunks_path}")

    # ── Step 4: Embed & build FAISS index ─────────────────────────────────────
    logger.info("Building FAISS index ...")
    index, embeddings = build_faiss_index(
        chunks,
        model_name=settings.embedding_model,
        device=settings.embedding_device,
        batch_size=settings.embedding_batch_size,
    )

    import faiss
    faiss_path = Path(settings.faiss_index_path)
    faiss_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(faiss_path))
    logger.success(f"Saved FAISS index -> {faiss_path}")
    np.save(index_dir / "embeddings.npy", embeddings)

    # ── Step 5: Save metadata ─────────────────────────────────────────────────
    metadata = {
        "total_chunks":    len(chunks),
        "embedding_model": settings.embedding_model,
        "embedding_dim":   int(embeddings.shape[1]),
        "chunk_size":      settings.chunk_size,
        "chunk_overlap":   settings.chunk_overlap,
        "dataset_rows":    len(df),
        "domains":         sorted({c["domain"] for c in chunks}),
        "question_types":  sorted({c["question_type"] for c in chunks}),
        "processed_at":    time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    meta_path = Path(settings.metadata_path)
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    logger.success(f"Saved metadata -> {meta_path}")

    logger.success(
        "\n"
        "============================================================\n"
        "  Processing complete!\n"
        "============================================================\n"
        f"  Chunks : {len(chunks)}\n"
        f"  Index  : {faiss_path}\n"
        "\n"
        "  Start the server:\n"
        "    uvicorn app.main:app --reload --port 8000\n"
        "\n"
        "  Open the chatbot:\n"
        "    http://127.0.0.1:8000/index.html\n"
        "============================================================"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="One-time RAG dataset processing pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Dataset: https://www.kaggle.com/datasets/frankossai/natural-questions-dataset\n"
            "\nExamples:\n"
            "  # Download automatically and process:\n"
            "  python scripts/process_dataset.py\n\n"
            "  # If you downloaded the CSV manually into data/raw/:\n"
            "  python scripts/process_dataset.py --skip-download"
        ),
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip download -- use CSV already in data/raw/",
    )
    args = parser.parse_args()
    main(args)