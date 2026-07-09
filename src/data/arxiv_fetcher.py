import os
import requests
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

@dataclass
class Paper:
    arxiv_id: str
    title: str
    authors: List[str]
    abstract: str
    pdf_url: str
    published: str

class ArXivFetcher:
    """Fetches academic literature metadata and PDFs from the arXiv API."""
    def __init__(self, download_dir: str = "data/downloads"):
        self.download_dir = download_dir
        os.makedirs(self.download_dir, exist_ok=True)
        
        # In-memory mock database of papers for reliable offline usage
        self.mock_papers = [
            Paper(
                arxiv_id="2010.11929",
                title="An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
                authors=["Alexey Dosovitskiy", "Lucas Beyer", "Alexander Kolesnikov", "Dirk Weissenborn", "Xiaohua Zhai"],
                abstract="While the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. In vision, attention is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place. We show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks.",
                pdf_url="https://arxiv.org/pdf/2010.11929.pdf",
                published="2020-10-22"
            ),
            Paper(
                arxiv_id="1706.03762",
                title="Attention Is All You Need",
                authors=["Ashish Vaswani", "Noam Shazeer", "Niki Parmar", "Jakob Uszkoreit", "Llion Jones", "Aidan N. Gomez", "Lukasz Kaiser", "Illia Polosukhin"],
                abstract="The dominant sequence transduction models are based on complex recurrent or convolutional neural networks in an encoder-decoder configuration. The best performing models also connect the encoder and decoder through an attention mechanism. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely.",
                pdf_url="https://arxiv.org/pdf/1706.03762.pdf",
                published="2017-06-12"
            ),
            Paper(
                arxiv_id="2303.18223",
                title="A Survey of Large Language Models",
                authors=["Wayne Xin Zhao", "Kun Zhou", "Junyi Li", "Tianyi Tang", "Xiaolei Wang", "Yupeng Hou", "Yingqian Min", "Beichen Zhang"],
                abstract="Large language models (LLMs) have emerged as a significant milestone in artificial intelligence, demonstrating remarkable capabilities in understanding, generation, and reasoning. This survey presents an overview of the key concepts, architectures, training methodologies, and evaluation strategies of modern LLMs, focusing on GPT-4, LLaMA, and ChatGLM.",
                pdf_url="https://arxiv.org/pdf/2303.18223.pdf",
                published="2023-03-31"
            ),
            Paper(
                arxiv_id="2005.14165",
                title="Language Models are Few-Shot Learners",
                authors=["Tom B. Brown", "Benjamin Mann", "Nick Ryder", "Melanie Subbiah", "Jared Kaplan", "Prafulla Dhariwal", "Arvind Neelakantan", "Pranav Shyam"],
                abstract="We demonstrate that scaling up language models greatly improves task-agnostic, few-shot performance, sometimes even reaching competitiveness with prior state-of-the-art fine-tuning approaches. Specifically, we train GPT-3, an autoregressive language model with 175 billion parameters, 10x more than any previous non-sparse language model, and evaluate its performance on a wide variety of NLP tasks.",
                pdf_url="https://arxiv.org/pdf/2005.14165.pdf",
                published="2020-05-28"
            ),
            Paper(
                arxiv_id="2203.02155",
                title="Training language models to follow instructions with human feedback",
                authors=["Long Ouyang", "Jeff Wu", "Xu Jiang", "Diogo Almeida", "Carroll L. Wainwright", "Pamela Mishkin", "Chong Zhang", "Sandhini Agarwal", "Katarina Slama", "Alex Ray", "John Schulman", "Jacob Hilton", "Fraser Kelton", "Luke Miller", "Maddie Simens", "Amanda Askell", "Peter Welman", "Paul Christiano", "Jan Leike", "Ryan Lowe"],
                abstract="Making language models bigger does not inherently make them better at following a user's intent. For example, large language models can generate outputs that are untruthful, toxic, or simply not helpful to the user. In this work, we show how to fine-tune language models on a wide range of tasks using reinforcement learning from human feedback (RLHF) to align them with user intent.",
                pdf_url="https://arxiv.org/pdf/2203.02155.pdf",
                published="2022-03-04"
            )
        ]

    def fetch_papers(self, query: str, max_results: int = 5, use_mock: bool = False) -> List[Paper]:
        """Queries arXiv API or falls back to mock dataset."""
        if use_mock or not query.strip():
            logger_info = f"Using mock papers database (count: {len(self.mock_papers)})."
            print(logger_info)
            return self.mock_papers[:max_results]

        try:
            import arxiv
            # Perform query
            search = arxiv.Search(
                query=query,
                max_results=max_results,
                sort_by=arxiv.SortCriterion.Relevance
            )
            papers = []
            for result in search.results():
                papers.append(Paper(
                    arxiv_id=result.entry_id.split("/abs/")[-1].split("v")[0],
                    title=result.title,
                    authors=[author.name for author in result.authors],
                    abstract=result.summary,
                    pdf_url=result.pdf_url,
                    published=str(result.published.date())
                ))
            if not papers:
                return self.mock_papers[:max_results]
            return papers
        except Exception as e:
            print(f"Error calling arXiv API: {e}. Falling back to mock dataset.")
            return self.mock_papers[:max_results]

    def download_pdf(self, paper: Paper) -> str:
        """Downloads arXiv PDF and saves to local download directory."""
        filename = f"{paper.arxiv_id}.pdf"
        filepath = os.path.join(self.download_dir, filename)
        if os.path.exists(filepath):
            return filepath
            
        try:
            response = requests.get(paper.pdf_url, timeout=15)
            if response.status_code == 200:
                with open(filepath, "wb") as f:
                    f.write(response.content)
                return filepath
        except Exception as e:
            print(f"Failed to download PDF {paper.pdf_url}: {e}")
            
        # Create a mock text file if download fails or is offline
        mock_pdf_path = os.path.join(self.download_dir, f"{paper.arxiv_id}.txt")
        with open(mock_pdf_path, "w") as f:
            f.write(f"Title: {paper.title}\n")
            f.write(f"Authors: {', '.join(paper.authors)}\n")
            f.write(f"Abstract: {paper.abstract}\n")
        return mock_pdf_path
