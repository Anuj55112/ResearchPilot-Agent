import os
from fastapi import FastAPI, HTTPException, Query, Body
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

# Package imports
from src.config import load_config
from src.data.arxiv_fetcher import ArXivFetcher, Paper
from src.data.pdf_parser import PDFParser
from src.graph.citation_graph import CitationGraph
from src.models.embedder import SentenceEmbedder
from src.models.summarizer import ExtractiveSummarizer
from src.search.vector_store import SimpleVectorStore
from src.search.rag_engine import RAGEngine
from src.agents.review_agent import LiteratureReviewAgent

app = FastAPI(
    title="ResearchPilot AI - Autonomous Academic Review Agent",
    description="REST API for paper crawling, citation network graphing, and extractive RAG synthesis.",
    version="1.0.0"
)

# Load configuration
config = load_config()

# Global instances initialized lazily
FETCHER = ArXivFetcher(download_dir=config.arxiv_download_dir)
PARSER = PDFParser()
EMBEDDER = SentenceEmbedder(model_name=config.rag_embedding_model)
SUMMARIZER = ExtractiveSummarizer()
VECTOR_STORE = SimpleVectorStore()
RAG_ENGINE = RAGEngine(EMBEDDER, VECTOR_STORE)
REVIEW_AGENT = LiteratureReviewAgent(SUMMARIZER)

# Active paper database cache
PAPERS_CACHE: Dict[str, Paper] = {}

class QueryRequest(BaseModel):
    query: str
    max_results: Optional[int] = 5

class AskRequest(BaseModel):
    question: str

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "embedder_dimension": EMBEDDER.dim,
        "indexed_chunks": len(VECTOR_STORE.documents),
        "cached_papers": len(PAPERS_CACHE)
    }

@app.post("/search")
def search_arxiv(request: QueryRequest):
    """Searches arXiv for papers, downloads them, and indexes them into the vector store."""
    try:
        papers = FETCHER.fetch_papers(request.query, max_results=request.max_results)
        
        indexed_count = 0
        for paper in papers:
            # Add to local catalog cache
            PAPERS_CACHE[paper.arxiv_id] = paper
            
            # Download and Parse PDF (or read text)
            filepath = FETCHER.download_pdf(paper)
            sections = PARSER.parse_pdf(filepath, paper.arxiv_id)
            
            # Index sections into RAG Vector Store
            for section_name, section_text in sections.items():
                if section_text.strip():
                    emb = EMBEDDER.encode([section_text])
                    meta = {
                        "arxiv_id": paper.arxiv_id,
                        "title": paper.title,
                        "section": section_name
                    }
                    VECTOR_STORE.add_documents([section_text], emb, [meta])
                    indexed_count += 1
                    
        return {
            "query": request.query,
            "results_count": len(papers),
            "indexed_chunks": indexed_count,
            "papers": [
                {
                    "arxiv_id": p.arxiv_id,
                    "title": p.title,
                    "authors": p.authors,
                    "published": p.published
                }
                for p in papers
            ]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search/Ingestion failed: {e}")

@app.post("/analyze")
def analyze_network():
    """Builds and analyzes the citation graph of all currently cached papers."""
    if not PAPERS_CACHE:
        # Load default mocks to make sure endpoint works out-of-the-box
        papers = FETCHER.fetch_papers("", use_mock=True)
        for p in papers:
            PAPERS_CACHE[p.arxiv_id] = p
            
    try:
        graph = CitationGraph()
        
        # Add nodes
        for paper in PAPERS_CACHE.values():
            graph.add_paper(paper.arxiv_id, paper.title, paper.authors)
            
        # Add edges (citations)
        for arxiv_id, paper in PAPERS_CACHE.items():
            # In mock or real mode, fetcher downloaded paths have citations
            filename = f"{arxiv_id}.pdf"
            filepath = os.path.join(config.arxiv_download_dir, filename)
            if not os.path.exists(filepath):
                filepath = os.path.join(config.arxiv_download_dir, f"{arxiv_id}.txt")
                
            citations = PARSER.extract_citations(filepath, arxiv_id)
            for target_id in citations:
                graph.add_citation(arxiv_id, target_id)
                
        metrics = graph.compute_metrics()
        influential = graph.get_influential_papers(limit=3)
        graph_data = graph.export_graph_json()
        
        return {
            "node_count": len(graph.graph),
            "edge_count": len(graph.graph.edges),
            "metrics": metrics,
            "influential_hubs": [
                {"arxiv_id": idx, "pagerank_score": score}
                for idx, score in influential
            ],
            "graph": graph_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph construction failed: {e}")

@app.post("/review")
def generate_review(request: QueryRequest):
    """Orchestrates literature report synthesis over matching papers."""
    # Ensure cached papers match query
    papers = list(PAPERS_CACHE.values())
    if not papers:
        # Run search first to seed data
        search_arxiv(request)
        papers = list(PAPERS_CACHE.values())
        
    try:
        # Re-build graph
        graph = CitationGraph()
        for p in papers:
            graph.add_paper(p.arxiv_id, p.title, p.authors)
            
        for arxiv_id in PAPERS_CACHE:
            filename = f"{arxiv_id}.pdf"
            filepath = os.path.join(config.arxiv_download_dir, filename)
            if not os.path.exists(filepath):
                filepath = os.path.join(config.arxiv_download_dir, f"{arxiv_id}.txt")
                
            citations = PARSER.extract_citations(filepath, arxiv_id)
            for target_id in citations:
                graph.add_citation(arxiv_id, target_id)
                
        review_markdown = REVIEW_AGENT.generate_review(request.query, papers, graph)
        return {
            "query": request.query,
            "markdown": review_markdown
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Review compilation failed: {e}")

@app.post("/ask")
def query_rag(request: AskRequest):
    """Executes search-and-generate over the indexed paper chunk vector store."""
    try:
        res = RAG_ENGINE.ask(request.question)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG QA lookup failed: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.api:app", host=config.api_host, port=config.api_port, reload=True)
