import pytest
from src.graph.citation_graph import CitationGraph

def test_citation_graph():
    graph = CitationGraph()
    
    # Add nodes
    graph.add_paper("A", "Title A", ["Author A"])
    graph.add_paper("B", "Title B", ["Author B"])
    
    # Add citations (A cites B)
    graph.add_citation("A", "B")
    
    metrics = graph.compute_metrics()
    
    # B has in-degree of 1.0 (since A cites B) and A has in-degree of 0.0
    assert metrics["degree"]["B"] == 1.0
    assert metrics["degree"]["A"] == 0.0
    
    # PageRank score of B should be higher than A
    assert metrics["pagerank"]["B"] > metrics["pagerank"]["A"]
    
    influential = graph.get_influential_papers(limit=1)
    assert influential[0][0] == "B"
