# Model Card: ResearchPilot AI

This model card documents the specifications and details of the analysis and representation models deployed within the **ResearchPilot AI** platform.

## Model Details
- **Developer**: Portfolio Owner
- **Model Types**:
  - **SentenceEmbedder**: Dense text representations generated using the `all-MiniLM-L6-v2` SentenceTransformer architecture.
  - **ExtractiveSummarizer**: Extractive tf-idf sentence scoring and summarization pipeline.
  - **CitationGraph**: Stateful topology networks mapping citations and calculating centrality metrics via NetworkX.
- **Task**: Academic literature parsing, citation centrality estimation, and semantic QA retrieval.
- **License**: Apache 2.0 (derived from assafelovic/gpt-researcher)

## Intended Use
- **Primary Intended Use**: Research, paper discovery, literature summarization, and citation hub identification.
- **Out of Scope Use**: Direct academic publishing of generated review summaries without manual verification and human peer-review loops.

## Datasets & Evaluation
- **Data Source**: Fetched dynamically from public arXiv REST endpoints.
- **Pre-cached Mocks**: Defaults to classic machine learning papers (Dosovitskiy, Vaswani, Zhao, Brown, Ouyang) for offline operations.
- **Evaluation**: Performance verified using internal node linkage consistency and sentence relevance tf-idf scores.

## Limitations
- Highly dependent on the accuracy of PDF extractors (pdfplumber/pymupdf) to segment sections and bibliography entries.
- PageRank scores require a connected component representation to resolve network influence correctly.
