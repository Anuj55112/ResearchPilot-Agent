import pytest
from fastapi.testclient import TestClient
from app.api import app

client = TestClient(app)

def test_api_health():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"

def test_api_search():
    payload = {"query": "Attention", "max_results": 2}
    response = client.post("/search", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "papers" in data
    assert len(data["papers"]) > 0

def test_api_analyze():
    response = client.post("/analyze")
    assert response.status_code == 200
    data = response.json()
    assert "node_count" in data
    assert "graph" in data

def test_api_review():
    payload = {"query": "Transformer models", "max_results": 2}
    response = client.post("/review", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "markdown" in data
