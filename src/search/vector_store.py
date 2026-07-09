import os
import pickle
import numpy as np
from typing import List, Dict, Tuple, Any

class SimpleVectorStore:
    """FAISS-based vector index with an in-memory document metadata mapping."""
    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self.index = None
        self.documents: List[Dict[str, Any]] = []
        
        # Try loading FAISS
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            print("Successfully initialized FAISS index.")
        except Exception as e:
            print(f"Could not load FAISS: {e}. Using Numpy-based Cosine Vector Store.")

    def add_documents(self, texts: List[str], embeddings: np.ndarray, metadatas: List[Dict[str, Any]]):
        """Adds documents and their embeddings to index and metadata list."""
        assert len(texts) == len(metadatas) == len(embeddings)
        
        # Add to metadata cache
        for text, meta, emb in zip(texts, metadatas, embeddings):
            self.documents.append({
                "text": text,
                "metadata": meta,
                "embedding": emb
            })
            
        # Add to index if available
        if self.index is not None:
            # Normalize for cosine similarity
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            normalized_embeddings = embeddings / (norms + 1e-9)
            self.index.add(normalized_embeddings.astype(np.float32))

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[Dict[str, Any], float]]:
        """Finds the most similar documents."""
        if not self.documents:
            return []
            
        # Normalize query vector
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-9)
        
        # Standard FAISS search
        if self.index is not None:
            try:
                # Query index
                distances, indices = self.index.search(
                    query_norm.reshape(1, -1).astype(np.float32), 
                    top_k
                )
                results = []
                for dist, idx in zip(distances[0], indices[0]):
                    if idx != -1 and idx < len(self.documents):
                        results.append((self.documents[idx], float(dist)))
                return results
            except Exception as e:
                print(f"FAISS search failed: {e}. Falling back to Numpy search.")
                
        # Numpy manual search (cosine similarity)
        all_embeddings = np.stack([doc["embedding"] for doc in self.documents])
        norms = np.linalg.norm(all_embeddings, axis=1, keepdims=True)
        norm_embeddings = all_embeddings / (norms + 1e-9)
        
        scores = np.dot(norm_embeddings, query_norm.flatten())
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            results.append((self.documents[idx], float(scores[idx])))
            
        return results

    def save(self, filepath: str):
        """Saves store state as a pickle file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump({
                "documents": self.documents,
                "embedding_dim": self.embedding_dim
            }, f)

    def load(self, filepath: str):
        """Loads store state from a pickle file."""
        if not os.path.exists(filepath):
            return
        with open(filepath, "rb") as f:
            data = pickle.load(f)
            self.documents = data.get("documents", [])
            self.embedding_dim = data.get("embedding_dim", 384)
            
        # Re-initialize index and populate
        try:
            import faiss
            self.index = faiss.IndexFlatIP(self.embedding_dim)
            if self.documents:
                embs = np.stack([doc["embedding"] for doc in self.documents])
                norms = np.linalg.norm(embs, axis=1, keepdims=True)
                norm_embs = embs / (norms + 1e-9)
                self.index.add(norm_embs.astype(np.float32))
        except Exception:
            self.index = None
