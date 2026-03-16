"""
FastAPI application entry point.

Startup sequence:
1. Initialize logging
2. Create DB tables
3. Load pre-built FAISS index + chunks into memory
4. Register API routes

The FAISS index is loaded ONCE at startup from files created by:
    python scripts/process_dataset.py
All user requests hit the in-memory index — zero re-processing.
"""
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from loguru import logger

from app.core.config import get_settings
from app.core.logging import setup_logging
from app.db.database import init_db
from app.services.retrieval_service import load_index
from app.api.routes import router

settings = get_settings()


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ──────────────────────────────────────────────────────────────
    setup_logging(debug=settings.debug)
    logger.info("🚀 Starting RAG Chatbot API...")

    # Ensure data directories exist
    for d in ["data/raw", "data/processed", "data/index", "logs"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # Init database tables
    await init_db()
    logger.info("✅ Database initialized")

    # Load pre-built FAISS index
    loaded = load_index()
    if loaded:
        logger.success("✅ FAISS index loaded and ready")
    else:
        logger.warning(
            "⚠️  FAISS index not found. The /ask-question endpoint will return 503 "
            "until you run: python scripts/process_dataset.py"
        )

    logger.success("🎉 RAG Chatbot API is ready!")
    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("Shutting down RAG Chatbot API...")


# ── App factory ────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    app = FastAPI(
        title="RAG Chatbot API",
        description=(
            "Multilingual Retrieval-Augmented Generation Q&A system "
            "built on the Natural Questions dataset."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # CORS – allow the HTML frontend (file:// and local dev servers)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Gzip compression for large responses
    app.add_middleware(GZipMiddleware, minimum_size=1000)

    # Register all API routes under /api/v1
    app.include_router(router, prefix="/api/v1", tags=["RAG Q&A"])

    # ── Serve frontend static files ────────────────────────────────────────
    # Resolves to the sibling `frontend/` directory relative to `backend/`
    frontend_dir = Path(__file__).resolve().parent.parent.parent / "frontend"

    if frontend_dir.exists():
        # Serve static assets (css/, js/) under /static
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        # Serve index.html at / and /index.html
        @app.get("/", include_in_schema=False)
        @app.get("/index.html", include_in_schema=False)
        async def serve_index():
            return FileResponse(str(frontend_dir / "index.html"))

        logger.info(f"Frontend served from {frontend_dir}")
    else:
        logger.warning(f"Frontend directory not found at {frontend_dir}")

        @app.get("/", tags=["Root"])
        async def root():
            return {
                "message": "RAG Chatbot API",
                "version": "1.0.0",
                "docs": "/docs",
                "health": "/api/v1/health",
            }

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
        workers=1,  # Single worker to keep shared in-memory index consistent
    )
