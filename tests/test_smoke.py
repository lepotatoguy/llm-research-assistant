import pytest
from unittest.mock import patch, MagicMock


def test_router_document():
    from app.router import route_query, Route
    with patch("app.router._llm") as mock_llm:
        mock_llm.invoke.return_value = MagicMock(
            content='{"route": "document", "reason": "Question is about FlashAttention paper."}'
        )
        result = route_query("What is FlashAttention?")
    assert result.route == Route.DOCUMENT


def test_router_table():
    from app.router import route_query, Route
    with patch("app.router._llm") as mock_llm:
        mock_llm.invoke.return_value = MagicMock(
            content='{"route": "table", "reason": "Question asks for benchmark scores."}'
        )
        result = route_query("Which model has the highest MMLU score?")
    assert result.route == Route.TABLE


def test_router_hybrid():
    from app.router import route_query, Route
    with patch("app.router._llm") as mock_llm:
        mock_llm.invoke.return_value = MagicMock(
            content='{"route": "hybrid", "reason": "Needs both paper content and benchmark data."}'
        )
        result = route_query("What quantization methods exist and how do they rank on ARC?")
    assert result.route == Route.HYBRID


@pytest.mark.integration
def test_retriever_returns_results():
    """Requires ChromaDB index built via `make ingest`."""
    from app.retriever import retrieve
    chunks = retrieve("attention mechanism memory efficiency", k=3)
    assert len(chunks) == 3
    assert all(hasattr(c, "page_content") for c in chunks)


@pytest.mark.integration
def test_health_endpoint():
    """Requires FastAPI running on :8000."""
    import httpx
    resp = httpx.get("http://localhost:8000/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}
