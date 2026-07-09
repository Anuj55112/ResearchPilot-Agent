import pytest
from src.models.embedder import SentenceEmbedder
from src.search.vector_store import SimpleVectorStore
from src.search.rag_engine import RAGEngine

def test_rag_engine_ask():
    embedder = SentenceEmbedder()
    vector_store = SimpleVectorStore()
    
    # Add dummy document
    text = "The self-attention module computes dynamic token alignments."
    meta = {"title": "Attention Paper", "arxiv_id": "1706.03762", "section": "Methodology"}
    emb = embedder.encode([text])
    
    vector_store.add_documents([text], emb, [meta])
    
    rag = RAGEngine(embedder, vector_store)
    res = rag.ask("How does the self-attention module behave?")
    
    assert "insights" in res["answer"]
    assert len(res["citations"]) > 0
    assert res["citations"][0]["arxiv_id"] == "1706.03762"
