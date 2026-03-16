"""
Integration tests for the RAG Chatbot API.
Run with: pytest tests/ -v
"""
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app


@pytest.fixture
async def client():
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as ac:
        yield ac


@pytest.mark.asyncio
async def test_root(client):
    r = await client.get("/")
    assert r.status_code == 200
    assert "RAG Chatbot API" in r.json()["message"]


@pytest.mark.asyncio
async def test_health(client):
    r = await client.get("/api/v1/health")
    assert r.status_code == 200
    data = r.json()
    assert "status" in data
    assert "index_loaded" in data


@pytest.mark.asyncio
async def test_ask_question_no_index(client):
    """Should return 503 when index is not loaded."""
    from app.services import retrieval_service
    original = retrieval_service._index
    retrieval_service._index = None

    r = await client.post("/api/v1/ask-question", json={"question": "What is machine learning?"})
    assert r.status_code == 503

    retrieval_service._index = original


@pytest.mark.asyncio
async def test_cache_stats(client):
    r = await client.get("/api/v1/cache/stats")
    assert r.status_code == 200
    data = r.json()
    assert "hits" in data
    assert "misses" in data


@pytest.mark.asyncio
async def test_conversation_clear(client):
    r = await client.delete("/api/v1/conversation/test-session-123")
    assert r.status_code == 200


@pytest.mark.asyncio
async def test_evaluate_empty(client):
    r = await client.post("/api/v1/evaluate", json={"test_cases": [], "top_k": 5})
    # Empty test cases should still return a valid response
    assert r.status_code in (200, 422)
