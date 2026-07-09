import numpy as np
from typing import List, Dict, Any, Tuple

from src.models.embedder import SentenceEmbedder
from src.search.vector_store import SimpleVectorStore

class RAGEngine:
    """Orchestrates query embedding, vector search, and extractive QA generation with citations."""
    def __init__(self, embedder: SentenceEmbedder, vector_store: SimpleVectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def ask(self, query: str, top_k: int = 4) -> Dict[str, Any]:
        """Runs RAG lookup and generates answer with citations."""
        query_emb = self.embedder.encode([query])[0]
        results = self.vector_store.search(query_emb, top_k=top_k)
        
        if not results:
            return {
                "answer": "No relevant literature chunks indexed. Please search and index papers first.",
                "citations": []
            }
            
        context_blocks = []
        citations = []
        
        for doc, score in results:
            meta = doc["metadata"]
            title = meta.get("title", "Unknown Paper")
            arxiv_id = meta.get("arxiv_id", "N/A")
            text = doc["text"]
            
            # Format block
            block = f"[{title} (arXiv:{arxiv_id})]: {text}"
            context_blocks.append(block)
            
            citations.append({
                "title": title,
                "arxiv_id": arxiv_id,
                "score": score
            })
            
        context = "\n\n".join(context_blocks)
        
        # Build answer
        # Generate extractive explanation using the context
        answer = f"Based on the retrieved context, literature indicates the following key insights regarding your query '{query}':\n\n"
        
        # Add sentences matching search keywords
        keywords = [kw.lower() for kw in query.split() if len(kw) > 3]
        found_matches = False
        
        for doc, _ in results:
            text = doc["text"]
            for sentence in text.split("."):
                sentence = sentence.strip()
                if any(kw in sentence.lower() for kw in keywords):
                    answer += f"- {sentence} (arXiv:{doc['metadata']['arxiv_id']})\n"
                    found_matches = True
                    break
            if found_matches:
                break
                
        if not found_matches:
            # Fallback to general highlights
            top_meta = results[0][0]["metadata"]
            answer += f"- The primary reference indicates: '{results[0][0]['text'][:200]}...' (arXiv:{top_meta['arxiv_id']})\n"
            
        answer += "\nCitations included in synthesis report."
        
        return {
            "answer": answer,
            "citations": citations,
            "context": context
        }
