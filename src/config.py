import os
import yaml
from pathlib import Path
from typing import Any, Dict

class Config:
    def __init__(self, config_dict: Dict[str, Any]):
        self.raw = config_dict
        
        # arXiv config
        arxiv = config_dict.get("arxiv", {})
        self.arxiv_max_results: int = arxiv.get("max_results", 15)
        self.arxiv_sort_by: str = arxiv.get("sort_by", "relevance")
        self.arxiv_download_dir: str = arxiv.get("download_dir", "data/downloads")
        
        # Graph config
        graph = config_dict.get("graph", {})
        self.graph_pagerank_alpha: float = graph.get("pagerank_alpha", 0.85)
        self.graph_min_degree: float = graph.get("min_degree_centrality", 0.1)
        
        # RAG config
        rag = config_dict.get("rag", {})
        self.rag_chunk_size: int = rag.get("chunk_size", 500)
        self.rag_chunk_overlap: int = rag.get("chunk_overlap", 50)
        self.rag_embedding_model: str = rag.get("embedding_model", "all-MiniLM-L6-v2")
        self.rag_index_path: str = rag.get("index_path", "data/vector_store")
        
        # API config
        api = config_dict.get("api", {})
        self.api_host: str = api.get("host", "0.0.0.0")
        self.api_port: int = api.get("port", 8003)
        
        # UI config
        ui = config_dict.get("ui", {})
        self.ui_port: int = ui.get("port", 8504)

def load_config(config_path: str = "") -> Config:
    if not config_path:
        current_dir = Path(__file__).resolve().parent
        config_path = str(current_dir.parent / "configs" / "config.yaml")
        
    if not os.path.exists(config_path):
        return Config({})
        
    with open(config_path, "r") as f:
        config_dict = yaml.safe_load(f) or {}
    return Config(config_dict)
