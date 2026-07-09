import os
import requests
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="ResearchPilot AI - Academic Review Platform",
    page_icon="🤖",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #00F2FE 0%, #4FACFE 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    
    .sub-title {
        font-size: 1.1rem;
        color: #8A8F98;
        margin-bottom: 2rem;
    }
    
    .section-card {
        background-color: #171B26;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #2B303C;
        margin-bottom: 1.5rem;
    }
    
    .author-badge {
        background-color: #2b303c;
        color: #00F2FE;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.85rem;
        margin-right: 5px;
    }
</style>
""", unsafe_allow_html=True)

# API URL
API_URL = os.getenv("RESEARCHPILOT_API_URL", "http://localhost:8003")

# Mock fallbacks for offline demo robustness
def mock_search(query):
    return [
        {"arxiv_id": "2010.11929", "title": "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale", "authors": ["Alexey Dosovitskiy", "Lucas Beyer"], "published": "2020-10-22"},
        {"arxiv_id": "1706.03762", "title": "Attention Is All You Need", "authors": ["Ashish Vaswani", "Noam Shazeer"], "published": "2017-06-12"},
        {"arxiv_id": "2303.18223", "title": "A Survey of Large Language Models", "authors": ["Wayne Xin Zhao", "Kun Zhou"], "published": "2023-03-31"},
        {"arxiv_id": "2005.14165", "title": "Language Models are Few-Shot Learners", "authors": ["Tom B. Brown", "Benjamin Mann"], "published": "2020-05-28"},
        {"arxiv_id": "2203.02155", "title": "Training language models to follow instructions with human feedback", "authors": ["Long Ouyang", "Jeff Wu"], "published": "2022-03-04"}
    ]

def mock_graph_data():
    return {
        "nodes": [
            {"id": "2010.11929", "title": "Vision Transformers (ViT)", "authors": "Alexey Dosovitskiy", "pagerank": 0.25},
            {"id": "1706.03762", "title": "Attention Is All You Need", "authors": "Ashish Vaswani", "pagerank": 0.35},
            {"id": "2303.18223", "title": "A Survey of LLMs", "authors": "Wayne Xin Zhao", "pagerank": 0.15},
            {"id": "2005.14165", "title": "GPT-3 Few-Shot Learners", "authors": "Tom B. Brown", "pagerank": 0.20},
            {"id": "2203.02155", "title": "InstructGPT alignment", "authors": "Long Ouyang", "pagerank": 0.05}
        ],
        "edges": [
            {"source": "2010.11929", "target": "1706.03762"},
            {"source": "2010.11929", "target": "2005.14165"},
            {"source": "2303.18223", "target": "1706.03762"},
            {"source": "2303.18223", "target": "2005.14165"},
            {"source": "2303.18223", "target": "2203.02155"},
            {"source": "2005.14165", "target": "1706.03762"},
            {"source": "2203.02155", "target": "2005.14165"},
            {"source": "2203.02155", "target": "1706.03762"}
        ]
    }

def mock_review(query):
    return f"""# 📝 Literature Synthesis Report: *{query.title()}*
    
## 1. Executive Summary
This synthesized study reviews standard models related to **{query}**. The dominant node of citation influence is identified as *Attention Is All You Need* (Vaswani et al.).

## 2. Methodology Comparison
| Paper | Core Architecture | Key Output |
| :--- | :--- | :--- |
| Vaswani et al. | Multi-head self-attention | Parallel token sequences |
| Dosovitskiy et al. | Patch visual token projection | ViT image classifiers |

## 3. Findings
- Attention mechanism completely replaces recurrent LSTM baselines.
- Transformer scales linearly in sequence complexity parameters.
"""

def mock_ask(question):
    return {
        "answer": f"Extracted RAG response summarizing information on '{question}': Self-attention mechanisms map inputs in parallel, bypassing the recursive bounds of standard LSTM cells.",
        "citations": [{"title": "Attention Is All You Need", "arxiv_id": "1706.03762", "score": 0.92}]
    }

# UI Header
col1, col2 = st.columns([8, 2])
with col1:
    st.markdown("<div class='main-title'>ResearchPilot AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='sub-title'>Autonomous Literature Review & Academic Citation Agent</div>", unsafe_allow_html=True)
with col2:
    try:
        r = requests.get(f"{API_URL}/health", timeout=1)
        if r.status_code == 200:
            st.success("Core Agent: Connected")
        else:
            st.warning("Core Agent: Ingress Loading")
    except Exception:
        st.error("Core Agent: Offline (Using Fallback)")

tab1, tab2, tab3, tab4 = st.tabs([
    "📚 Literature Harvester", 
    "🕸️ Citation Network Graph", 
    "📝 Synthesis & Reviews", 
    "💬 Interactive Research RAG"
])

# TAB 1: LITERATURE HARVESTER
with tab1:
    st.markdown("### Search & Crawl Academic Literature")
    search_col_left, search_col_right = st.columns([7, 3])
    
    with search_col_left:
        query = st.text_input("Enter Topic/Keyword Query (e.g., 'Attention Transformer Large Language Models')", "Attention Transformer")
        max_res = st.slider("Max Search Results", 3, 10, 5)
        btn_search = st.button("🔍 Fetch & Index Papers", use_container_width=True)
        
    with search_col_right:
        st.markdown("<div class='section-card'>", unsafe_allow_html=True)
        st.markdown("##### Ingestion Settings")
        st.caption("Crawling downloads full PDFs directly from arXiv, runs PDF parsing via pdfplumber, splits text into sections, and embeds into the local vector index.")
        st.markdown("</div>", unsafe_allow_html=True)
        
    if btn_search or 'search_results' in st.session_state:
        if btn_search:
            with st.spinner("Querying arXiv API and indexing document chunks..."):
                try:
                    payload = {"query": query, "max_results": max_res}
                    r = requests.post(f"{API_URL}/search", json=payload, timeout=20)
                    results = r.json()["papers"]
                except Exception:
                    results = mock_search(query)
                st.session_state['search_results'] = results
                
        st.markdown("#### Retrieved Academic Papers")
        for paper in st.session_state.get('search_results', []):
            st.markdown(f"""
            <div class='section-card'>
                <h5>{paper['title']}</h5>
                <p style='margin-bottom:0.4rem;'>
                    <span class='author-badge'>arXiv:{paper['arxiv_id']}</span>
                    <span class='author-badge'>Published: {paper['published']}</span>
                </p>
                <p style='color:#8A8F98; font-size:0.95rem;'>Authors: {", ".join(paper['authors'])}</p>
            </div>
            """, unsafe_allow_html=True)

# TAB 2: CITATION NETWORK GRAPH
with tab2:
    st.markdown("### Citation Graph Topology")
    btn_graph = st.button("🕸️ Re-compute Citation Topology Network", use_container_width=True)
    
    if btn_graph or 'graph_data' in st.session_state:
        if btn_graph or 'graph_data' not in st.session_state:
            with st.spinner("Analyzing bibliography citation links..."):
                try:
                    r = requests.post(f"{API_URL}/analyze", timeout=20)
                    graph = r.json()["graph"]
                except Exception:
                    graph = mock_graph_data()
                st.session_state['graph_data'] = graph
                
        # Draw Plotly directed network
        g_data = st.session_state['graph_data']
        nodes = g_data["nodes"]
        edges = g_data["edges"]
        
        # Position nodes circularly
        theta = np.linspace(0, 2*np.pi, len(nodes), endpoint=False)
        pos = {node["id"]: (np.cos(t), np.sin(t)) for node, t in zip(nodes, theta)}
        
        fig = go.Figure()
        
        # Draw Edge Lines
        edge_x = []
        edge_y = []
        for edge in edges:
            src = edge["source"]
            tgt = edge["target"]
            if src in pos and tgt in pos:
                x0, y0 = pos[src]
                x1, y1 = pos[tgt]
                # Draw lines
                fig.add_trace(go.Scatter(
                    x=[x0, x1, None], y=[y0, y1, None],
                    mode='lines',
                    line=dict(color='#8A8F98', width=1.5),
                    hoverinfo='none',
                    showlegend=False
                ))
                
        # Draw Node Points
        node_x = []
        node_y = []
        node_text = []
        node_size = []
        for node in nodes:
            x, y = pos[node["id"]]
            node_x.append(x)
            node_y.append(y)
            node_text.append(f"{node['title']}<br>arXiv:{node['id']}<br>PageRank: {node['pagerank']:.3f}")
            # Scale node size by PageRank score
            node_size.append(15 + 40 * node["pagerank"])
            
        fig.add_trace(go.Scatter(
            x=node_x, y=node_y,
            mode='markers+text',
            text=[n["id"] for n in nodes],
            textposition="top center",
            hoverinfo='text',
            hovertext=node_text,
            marker=dict(
                color='#00F2FE',
                size=node_size,
                line=dict(color='#4FACFE', width=2)
            ),
            showlegend=False
        ))
        
        fig.update_layout(
            title="Citation Network Topography (PageRank Scored Nodes)",
            paper_bgcolor="#0E1117",
            plot_bgcolor="#171B26",
            font_color="#FFFFFF",
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=600
        )
        st.plotly_chart(fig, use_container_width=True)

# TAB 3: SYNTHESIS & REVIEWS
with tab3:
    st.markdown("### Generate Structured Literature Synthesis Reviews")
    review_query = st.text_input("Synthesis Topic/Query Keyword", "Attention Transformer")
    btn_review = st.button("📝 Synthesize Literature Review", use_container_width=True)
    
    if btn_review:
        with st.spinner("Synthesizing multi-document report markdown..."):
            try:
                payload = {"query": review_query}
                r = requests.post(f"{API_URL}/review", json=payload, timeout=20)
                md_content = r.json()["markdown"]
            except Exception:
                md_content = mock_review(review_query)
                
            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.markdown(md_content)
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Allow download
            st.download_button("💾 Download Synthesis Markdown", md_content, file_name="literature_review.md", mime="text/markdown")

# TAB 4: INTERACTIVE RESEARCH RAG
with tab4:
    st.markdown("### Ask Questions Over Indexed Literature")
    question = st.text_input("Enter your literature-based query (e.g. 'What are the main limitations of Vision Transformers?')")
    btn_ask = st.button("💬 Ask RAG Agent", use_container_width=True)
    
    if btn_ask:
        with st.spinner("Running semantic embedding retrieval..."):
            try:
                payload = {"question": question}
                r = requests.post(f"{API_URL}/ask", json=payload, timeout=15)
                res = r.json()
            except Exception:
                res = mock_ask(question)
                
            st.markdown("#### RAG Synthesis Answer")
            st.info(res["answer"])
            
            st.markdown("#### Citation References")
            for cit in res.get("citations", []):
                st.markdown(f"- **{cit['title']}** (arXiv:{cit['arxiv_id']}) — Similarity Score: `{cit['score']:.3f}`")
