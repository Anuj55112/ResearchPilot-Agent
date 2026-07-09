import pytest
from src.data.arxiv_fetcher import ArXivFetcher

def test_arxiv_fetcher_mock():
    fetcher = ArXivFetcher(download_dir="data/downloads")
    papers = fetcher.fetch_papers("", use_mock=True)
    
    assert len(papers) > 0
    assert papers[0].arxiv_id == "2010.11929"
    assert "Transformers" in papers[0].title
