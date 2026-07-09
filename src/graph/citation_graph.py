import networkx as nx
from typing import Dict, List, Tuple, Any

class CitationGraph:
    """Constructs and analyzes directed citation networks of papers using NetworkX."""
    def __init__(self):
        self.graph = nx.DiGraph()

    def add_paper(self, arxiv_id: str, title: str, authors: List[str]):
        """Adds a paper node with metadata attributes."""
        self.graph.add_node(
            arxiv_id,
            title=title,
            authors=", ".join(authors),
            degree=0
        )

    def add_citation(self, source_id: str, target_id: str):
        """Adds a directed citation edge from source_id to target_id (source cites target)."""
        if self.graph.has_node(source_id) and self.graph.has_node(target_id):
            self.graph.add_edge(source_id, target_id)

    def compute_metrics(self) -> Dict[str, Dict[str, float]]:
        """Calculates PageRank, degree, and betweenness centralities."""
        if len(self.graph) == 0:
            return {"pagerank": {}, "degree": {}, "betweenness": {}}
            
        # PageRank
        try:
            pagerank = nx.pagerank(self.graph, alpha=0.85)
        except Exception:
            pagerank = {node: 1.0/len(self.graph) for node in self.graph.nodes()}
            
        # In-degree Centrality (how many papers cite this node)
        degree = nx.in_degree_centrality(self.graph)
        
        # Betweenness Centrality
        try:
            betweenness = nx.betweenness_centrality(self.graph)
        except Exception:
            betweenness = {node: 0.0 for node in self.graph.nodes()}
            
        return {
            "pagerank": pagerank,
            "degree": degree,
            "betweenness": betweenness
        }

    def get_influential_papers(self, limit: int = 3) -> List[Tuple[str, float]]:
        """Identifies papers with highest PageRank score."""
        metrics = self.compute_metrics()
        pagerank = metrics["pagerank"]
        sorted_nodes = sorted(pagerank.items(), key=lambda x: x[1], reverse=True)
        return sorted_nodes[:limit]

    def export_graph_json(self) -> Dict[str, Any]:
        """Formats graph structure for client-side custom Plotly or D3 rendering."""
        metrics = self.compute_metrics()
        pagerank = metrics["pagerank"]
        degree = metrics["degree"]
        
        nodes = []
        for node, attrs in self.graph.nodes(data=True):
            nodes.append({
                "id": node,
                "title": attrs.get("title", "Unknown"),
                "authors": attrs.get("authors", ""),
                "pagerank": pagerank.get(node, 0.0),
                "in_degree": degree.get(node, 0.0)
            })
            
        edges = []
        for source, target in self.graph.edges():
            edges.append({
                "source": source,
                "target": target
            })
            
        return {
            "nodes": nodes,
            "edges": edges
        }
