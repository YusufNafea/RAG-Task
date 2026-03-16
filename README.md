# RAGBot — Multilingual RAG Chatbot

A full-stack **Retrieval-Augmented Generation (RAG)** Q&A system built on the [Natural Questions dataset] to represent the idea of RAG Systems based on the dataset: (https://www.kaggle.com/datasets/frankossai/natural-questions-dataset).


---
 
## Screenshots
 
### Chat Interface
![Chat Interface](pics/0.png)
*The main window*

![Chat Interface](pics/1.png)
*Ask any factual question — the system retrieves relevant documents and generates a grounded answer with confidence score, latency, and source count.*

![Chat Interface](pics/5.png)
*The system auto-detects the question language and replies in the same language. Tested with Arabic, English, French, and more.*
 
---
 
### Retrieved Sources
![Retrieved Sources](pics/2.png)
*The Sources panel shows every document retrieved for the last query, with similarity scores, domain tags, and question type labels.*
 


### Evaluation Pipeline
![Evaluation Panel](pics/3.png)
*Paste a JSON array of test cases and run BLEU, ROUGE-1, ROUGE-L evaluation with per-sample results and average latency.*
 
---
 
### Evaluation Results
![Evaluation Results](pics/4.png)
*Results breakdown per question — generated answer vs expected, with individual BLEU/ROUGE scores and millisecond latency.*
 
---

### FastAPI endpoints
![Evaluation Results](pics/7.png)
*Backend endpoints*
 
---

---

### Debugging
![Evaluation Results](pics/6.png)

 
---

## Architecture

```
User question
    │
    ▼
Query Service          ← normalize, detect language, expand query
    │
    ▼
Cache Service          ← return cached answer if available (TTL-based)
    │  (miss)
    ▼
Retrieval Service      ← FAISS similarity search (pre-built index, loaded once)
    │
    ▼
LLM Service            ← Groq API (llama-3.3-70b-versatile) generates grounded answer
    │
    ▼
Response + Sources     ← returned to frontend
```

The FAISS index is **built once** by `scripts/process_dataset.py` and loaded into memory at server startup. No re-processing happens per request.

---

## Quick Start

### 1 — Clone & setup

```bash
git clone <repo-url>
cd rag_chatbot/backend

python -m venv venv
source venv/bin/activate        
pip install -r requirements.txt
```

### 2 — Configure environment

```bash
cp .env.example .env
# Edit .env — add your GROQ_API_KEY (I've used the free Groq model)
```

### 3 — Process the dataset (ONE TIME ONLY)

This downloads the Natural Questions dataset, processes it into chunks, generates multilingual embeddings, and builds the FAISS index. Run once and store vectors to DB and then retrieve from it. 

```bash
cd backend
python scripts/process_dataset.py
```


Place the CSV in `backend/data/raw/` then run:

```bash
python scripts/process_dataset.py --skip-download
```

Processing produces:
```
data/
  raw/              ← original Kaggle CSV
  processed/
    cleaned_dataset.csv
    chunks.json     ← enriched text chunks
  index/
    faiss_index.bin ← FAISS vector index
    metadata.json   ← index stats
    embeddings.npy  ← raw embeddings (optional reuse)
```

### 4 — Start the backend

```bash
cd backend
uvicorn app.main:app --reload --port 8000
```

API docs available at: [http://localhost:8000/docs](http://localhost:8000/docs)

### 5 — Open the frontend

Start the `frontend/index.html`. 



## API Resources

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/ask-question` | Main Q&A endpoint |
| `GET`  | `/api/v1/health` | System health check |
| `POST` | `/api/v1/evaluate` | Evaluation framework |
| `GET`  | `/api/v1/conversation/{session_id}` | Get conversation history |
| `DELETE` | `/api/v1/conversation/{session_id}` | Clear conversation |
| `GET`  | `/api/v1/cache/stats` | Cache performance metrics |


## Dataset Processing Details

The `scripts/process_dataset.py` pipeline performs:

1. **Download** — Kaggle API pull of the Natural Questions dataset
2. **Normalization** — Column-name mapping, HTML/wikitext cleaning
3. **Chunking** — Overlapping word-level chunks (size=512, overlap=64)
4. **Metadata Enrichment**:
   - `domain` — science, history, geography, technology, sports, arts, politics, mathematics, general
   - `question_type` — factoid, definition, how_to, yes_no, comparison, causal, quantity
   - `difficulty` — easy / medium / hard (based on question + answer length)
5. **Embedding** — `paraphrase-multilingual-mpnet-base-v2` (768-dim, 50+ languages)
6. **Indexing** — FAISS `IndexFlatIP` (cosine similarity via normalized inner product)

---

## Configuration

All settings in `backend/.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | — | Required for LLM generation |
| `KAGGLE_USERNAME` | — | For automated dataset download |
| `KAGGLE_KEY` | — | Kaggle API key |
| `EMBEDDING_MODEL` | `paraphrase-multilingual-mpnet-base-v2` | Sentence Transformer model |
| `TOP_K` | `5` | Default retrieval results |
| `SIMILARITY_THRESHOLD` | `0.3` | Minimum cosine score |
| `CHUNK_SIZE` | `512` | Words per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between chunks |
| `CACHE_TTL` | `3600` | Cache TTL in seconds |
| `DATASET_MAX_ROWS` | `50000` | Rows to process from dataset |
| `LLM_MODEL` | `llama3-8b-8192` | Groq model name |

---

## Running Tests

```bash
cd backend
pytest tests/ -v
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Frontend | HTML5 · CSS3 · Vanilla JS |
| Backend | FastAPI · Uvicorn |
| Embeddings | Sentence Transformers (`paraphrase-multilingual-mpnet-base-v2`) |
| Vector Search | FAISS (`IndexFlatIP`) |
| LLM | Groq API (`llama3-8b-8192`) |
| Database | SQLAlchemy + SQLite (async) |
| Caching | TTLCache (in-memory) |
| Evaluation | BLEU · ROUGE · Precision@K · Recall@K |
| Dataset | Natural Questions (Kaggle) |

---

## Project Structure

```
rag_chatbot/
├── README.md
├── frontend/
│   ├── index.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       ├── api.js          ← backend API client
│       ├── ui.js           ← DOM rendering helpers
│       └── app.js          ← main controller
└── backend/
    ├── requirements.txt
    ├── .env.example
    ├── pytest.ini
    ├── app/
    │   ├── main.py         ← FastAPI app factory + lifespan
    │   ├── api/
    │   │   └── routes.py   ← all REST endpoints
    │   ├── core/
    │   │   ├── config.py   ← Pydantic settings
    │   │   └── logging.py  ← Loguru setup
    │   ├── db/
    │   │   └── database.py ← async engine + session
    │   ├── models/
    │   │   ├── database.py ← SQLAlchemy ORM models
    │   │   └── schemas.py  ← Pydantic request/response schemas
    │   └── services/
    │       ├── embedding_service.py   ← Sentence Transformer wrapper
    │       ├── retrieval_service.py   ← FAISS index loader + search
    │       ├── query_service.py       ← query processing + expansion
    │       ├── llm_service.py         ← Groq generation + prompting
    │       ├── cache_service.py       ← TTL in-memory cache
    │       ├── evaluation_service.py  ← BLEU, ROUGE, Precision@K
    │       └── rag_pipeline.py        ← end-to-end orchestrator
    ├── scripts/
    │   └── process_dataset.py  ← ONE-TIME preprocessing pipeline
    ├── data/                   ← created by process_dataset.py
    │   ├── raw/
    │   ├── processed/
    │   └── index/
    └── tests/
        ├── test_api.py
        ├── test_query_service.py
        └── test_evaluation.py
```

---

## Notes

- **Processing is one-time**: run `process_dataset.py` once, server loads the index on startup every subsequent run in under a second.
- **Multilingual**: the embedding model supports 50+ languages out of the box. Language is auto-detected per query.
- **Multi-turn conversations**: pass the same `session_id` across requests to maintain context.
- **Without a Groq key**: the system still retrieves and returns the best matching chunk text as a direct answer fallback.


