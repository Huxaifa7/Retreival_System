"""
Streamlit web interface for the Enhanced IR System.

This module provides a local web interface for querying the IR system,
displaying results with scores and snippets, and configuring hybrid weights.
"""

import streamlit as st
import os
import json
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np

from src.data_ingestion import DataIngestion
from src.text_preprocessing import TextPreprocessor
from src.models import Article, ProcessedDocument
from src.boolean_index import BooleanIndex
from src.tfidf_index import TFIDFIndex
from src.bm25_index import BM25Index
from src.embedding_index import EmbeddingIndex
from src.query_processor import QueryProcessor
from src.retrieval_engine import RetrievalEngine
from src.hybrid_ranker import HybridRanker
from src.reranker import Reranker
from src.config_loader import ConfigLoader


class IRWebInterface:
    """Web interface for the Enhanced IR System using Streamlit."""
    
    def __init__(self):
        """Initialize the web interface."""
        self.config = None
        self.documents = {}
        self.articles = []
        self.preprocessor = None
        self.boolean_index = None
        self.tfidf_index = None
        self.bm25_index = None
        self.embedding_index = None
        self.query_processor = None
        self.retrieval_engine = None
        self.hybrid_ranker = None
        self.reranker = None
        
    def load_system(self, config_path: str = "config/default_config.yaml"):
        """
        Load the IR system with configuration.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        if os.path.exists(config_path):
            self.config = ConfigLoader(config_path)
        else:
            st.warning(f"Config file not found at {config_path}, using defaults")
            self.config = ConfigLoader.create_default()
        
        # Initialize preprocessor
        self.preprocessor = TextPreprocessor()
        
    def load_indices(self, indices_path: str = "data/indices"):
        """
        Load pre-built indices from disk.
        
        Args:
            indices_path: Path to indices directory
        """
        indices_dir = Path(indices_path)
        
        if not indices_dir.exists():
            st.error(f"Indices directory not found: {indices_path}")
            st.info("Please build indices first using the CLI: `python -m src.cli index`")
            return False
        
        try:
            # Load documents
            docs_path = indices_dir / "processed_documents.json"
            if docs_path.exists():
                with open(docs_path, 'r', encoding='utf-8') as f:
                    docs_data = json.load(f)
                    
                # Reconstruct documents
                for doc_data in docs_data:
                    article = Article(
                        id=doc_data['id'],
                        title=doc_data['title'],
                        content=doc_data['content'],
                        metadata=doc_data.get('metadata', {}),
                        raw_text=doc_data.get('raw_text', '')
                    )
                    self.articles.append(article)
                    
                    # Create ProcessedDocument (simplified - entities not loaded)
                    proc_doc = ProcessedDocument(
                        id=doc_data['id'],
                        tokens=doc_data.get('tokens', []),
                        lemmas=doc_data.get('lemmas', []),
                        entities=[],  # Entities not saved in simple format
                        ngrams=doc_data.get('ngrams', []),
                        original=article
                    )
                    self.documents[doc_data['id']] = proc_doc
                
                st.success(f"Loaded {len(self.documents)} documents")
            else:
                st.error("Processed documents file not found")
                return False
            
            # Load Boolean index
            boolean_path = indices_dir / "boolean_index.pkl"
            if boolean_path.exists():
                self.boolean_index = BooleanIndex()
                self.boolean_index.load(str(boolean_path))
                st.success("Loaded Boolean index")
            
            # Load TF-IDF index
            tfidf_path = indices_dir / "tfidf_index.pkl"
            if tfidf_path.exists():
                self.tfidf_index = TFIDFIndex()
                self.tfidf_index.load(str(tfidf_path))
                st.success("Loaded TF-IDF index")
            
            # Load BM25 index
            bm25_path = indices_dir / "bm25_index.pkl"
            if bm25_path.exists():
                self.bm25_index = BM25Index()
                self.bm25_index.load(str(bm25_path))
                st.success("Loaded BM25 index")
            
            # Load Embedding index
            embedding_path = indices_dir / "embedding_index.pkl"
            if embedding_path.exists():
                self.embedding_index = EmbeddingIndex()
                self.embedding_index.load(str(embedding_path))
                st.success("Loaded Embedding index")
            
            # Initialize components
            self.query_processor = QueryProcessor(
                preprocessor=self.preprocessor,
                tfidf_index=self.tfidf_index,
                embedding_index=self.embedding_index
            )
            
            self.retrieval_engine = RetrievalEngine(
                boolean_index=self.boolean_index,
                tfidf_index=self.tfidf_index,
                bm25_index=self.bm25_index,
                embedding_index=self.embedding_index
            )
            
            # Get hybrid weights from config
            alpha = self.config.get('hybrid_weights.alpha', 0.4)
            beta = self.config.get('hybrid_weights.beta', 0.3)
            gamma = self.config.get('hybrid_weights.gamma', 0.3)
            
            self.hybrid_ranker = HybridRanker(alpha=alpha, beta=beta, gamma=gamma)
            
            if self.embedding_index:
                self.reranker = Reranker(
                    embedding_index=self.embedding_index,
                    documents=self.documents
                )
            
            return True
            
        except Exception as e:
            st.error(f"Error loading indices: {e}")
            return False
    
    def execute_search(
        self,
        query: str,
        strategy: str,
        top_k: int,
        enable_expansion: bool,
        enable_reranking: bool,
        alpha: float,
        beta: float,
        gamma: float
    ) -> List[Dict[str, Any]]:
        """
        Execute search with specified parameters.
        
        Args:
            query: Search query
            strategy: Retrieval strategy
            top_k: Number of results to return
            enable_expansion: Whether to enable query expansion
            enable_reranking: Whether to enable reranking
            alpha: BM25 weight for hybrid
            beta: TF-IDF weight for hybrid
            gamma: Embedding weight for hybrid
            
        Returns:
            List of result dictionaries
        """
        # Process query
        processed_query = self.query_processor.process_and_expand(
            query,
            enable_expansion=enable_expansion
        )
        
        # Execute retrieval based on strategy
        if strategy == "Boolean":
            query_terms = self.query_processor.to_boolean(processed_query)
            results = self.retrieval_engine.boolean_search(query_terms, operator="OR")
            results = results[:top_k]  # Limit results
            
        elif strategy == "TF-IDF":
            query_terms = processed_query.lemmas + processed_query.expanded_terms
            results = self.retrieval_engine.tfidf_search(query_terms, k=top_k)
            
        elif strategy == "BM25":
            query_terms = self.query_processor.to_bm25_terms(processed_query)
            results = self.retrieval_engine.bm25_search(query_terms, k=top_k)
            
        elif strategy == "Embedding":
            if not self.embedding_index:
                st.error("Embedding index not available. Please use Boolean, TF-IDF, or BM25 strategy instead.")
                st.info("To build the embedding index, run: `python rebuild_with_user_data.py`")
                return []
            results = self.retrieval_engine.embedding_search(query, k=top_k)
            
        elif strategy == "Hybrid":
            # Get results from all strategies
            query_terms_bm25 = self.query_processor.to_bm25_terms(processed_query)
            bm25_results = self.retrieval_engine.bm25_search(query_terms_bm25, k=top_k * 2)
            
            query_terms_tfidf = processed_query.lemmas + processed_query.expanded_terms
            tfidf_results = self.retrieval_engine.tfidf_search(query_terms_tfidf, k=top_k * 2)
            
            # Check if embedding index is available
            if self.embedding_index:
                embedding_results = self.retrieval_engine.embedding_search(query, k=top_k * 2)
            else:
                st.warning("Embedding index not available. Using BM25 + TF-IDF only (no semantic search).")
                embedding_results = []
            
            # Update hybrid ranker weights
            self.hybrid_ranker.alpha = alpha
            self.hybrid_ranker.beta = beta
            self.hybrid_ranker.gamma = gamma
            
            # Combine results
            results = self.hybrid_ranker.hybrid_search(
                bm25_results,
                tfidf_results,
                embedding_results,
                k=top_k
            )
        else:
            st.error(f"Unknown strategy: {strategy}")
            return []
        
        # Apply reranking if enabled
        if enable_reranking and self.reranker and self.embedding_index:
            query_embedding = self.embedding_index.encode_query(query)
            results = self.reranker.rerank(results, query_embedding, top_n=min(20, len(results)))
        
        # Generate enriched results
        enriched_results = []
        for doc_id, score in results:
            if doc_id not in self.documents:
                continue
            
            doc = self.documents[doc_id]
            article = doc.original
            
            # Generate snippet
            if self.reranker:
                snippet = self.reranker.generate_snippet(
                    article.content,
                    processed_query.lemmas,
                    max_length=200
                )
                highlighted_snippet = self.reranker.highlight_terms(
                    snippet,
                    processed_query.lemmas,
                    doc.entities
                )
            else:
                # Simple snippet without highlighting
                snippet = article.content[:200] + "..." if len(article.content) > 200 else article.content
                highlighted_snippet = snippet
            
            enriched_results.append({
                'doc_id': doc_id,
                'score': score,
                'title': article.title,
                'snippet': snippet,
                'highlighted_snippet': highlighted_snippet,
                'content': article.content,
                'metadata': article.metadata
            })
        
        return enriched_results


def main():
    """Main function to run the Streamlit web interface."""
    st.set_page_config(
        page_title="Enhanced IR System",
        page_icon="🔍",
        layout="wide"
    )
    
    st.title("🔍 Enhanced Information Retrieval System")
    st.markdown("---")
    
    # Initialize session state
    if 'ir_system' not in st.session_state:
        st.session_state.ir_system = IRWebInterface()
        st.session_state.system_loaded = False
        st.session_state.search_results = None
        st.session_state.search_time = None
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # System initialization
        st.subheader("System Setup")
        config_path = st.text_input(
            "Config Path",
            value="config/default_config.yaml"
        )
        indices_path = st.text_input(
            "Indices Path",
            value="data/indices"
        )
        
        if st.button("Load System", type="primary"):
            with st.spinner("Loading system..."):
                st.session_state.ir_system.load_system(config_path)
                success = st.session_state.ir_system.load_indices(indices_path)
                st.session_state.system_loaded = success
        
        if st.session_state.system_loaded:
            st.success("✅ System loaded successfully")
            
            # Display system info
            st.subheader("📊 System Info")
            st.metric("Documents", len(st.session_state.ir_system.documents))
            
            # Retrieval strategy selection
            st.subheader("🎯 Retrieval Strategy")
            
            # Show available strategies
            available_strategies = ["Boolean", "TF-IDF", "BM25"]
            if st.session_state.ir_system.embedding_index:
                available_strategies.extend(["Embedding", "Hybrid"])
                default_index = 4  # Hybrid
            else:
                st.caption("⚠️ Embedding & Hybrid require embedding index")
                available_strategies.extend(["Embedding", "Hybrid"])
                default_index = 2  # BM25
            
            strategy = st.selectbox(
                "Select Strategy",
                available_strategies,
                index=default_index
            )
            
            # Search parameters
            st.subheader("🔧 Search Parameters")
            top_k = st.slider("Top K Results", min_value=1, max_value=50, value=10)
            enable_expansion = st.checkbox("Enable Query Expansion", value=False)
            enable_reranking = st.checkbox("Enable Reranking", value=True)
            
            # Hybrid weights (only show for Hybrid strategy)
            if strategy == "Hybrid":
                st.subheader("⚖️ Hybrid Weights")
                st.caption("Adjust weights for combining retrieval strategies")
                
                alpha = st.slider(
                    "BM25 Weight (α)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.4,
                    step=0.05
                )
                beta = st.slider(
                    "TF-IDF Weight (β)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.3,
                    step=0.05
                )
                gamma = st.slider(
                    "Embedding Weight (γ)",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.3,
                    step=0.05
                )
                
                # Show weight sum
                weight_sum = alpha + beta + gamma
                if abs(weight_sum - 1.0) > 0.01:
                    st.warning(f"⚠️ Weights sum to {weight_sum:.2f} (recommended: 1.0)")
                else:
                    st.info(f"✓ Weights sum to {weight_sum:.2f}")
            else:
                # Use default weights for non-hybrid strategies
                alpha, beta, gamma = 0.4, 0.3, 0.3
        else:
            st.info("👆 Load the system to begin")
            strategy = "Hybrid"
            top_k = 10
            enable_expansion = False
            enable_reranking = True
            alpha, beta, gamma = 0.4, 0.3, 0.3
    
    # Main content area
    if not st.session_state.system_loaded:
        st.info("👈 Please load the system from the sidebar to begin searching")
        st.markdown("""
        ### Getting Started
        
        1. **Load System**: Click "Load System" in the sidebar
        2. **Enter Query**: Type your search query in the search box
        3. **Select Strategy**: Choose a retrieval strategy (Boolean, TF-IDF, BM25, Embedding, or Hybrid)
        4. **View Results**: See ranked results with scores and highlighted snippets
        
        ### Features
        
        - **Multiple Retrieval Strategies**: Choose from Boolean, TF-IDF, BM25, embedding-based, or hybrid search
        - **Query Expansion**: Optionally expand queries with synonyms for better recall
        - **Reranking**: Refine results using semantic similarity
        - **Configurable Weights**: Adjust hybrid ranking weights in real-time
        - **Rich Results**: View results with relevance scores, snippets, and highlighted terms
        """)
    else:
        # Query input
        st.subheader("🔎 Search Query")
        query = st.text_input(
            "Enter your search query",
            placeholder="e.g., artificial intelligence in healthcare",
            label_visibility="collapsed"
        )
        
        col1, col2 = st.columns([1, 5])
        with col1:
            search_button = st.button("Search", type="primary", use_container_width=True)
        with col2:
            if st.session_state.search_results:
                st.caption(f"Found {len(st.session_state.search_results)} results in {st.session_state.search_time:.3f}s")
        
        # Execute search
        if search_button and query:
            import time
            start_time = time.time()
            
            with st.spinner("Searching..."):
                results = st.session_state.ir_system.execute_search(
                    query=query,
                    strategy=strategy,
                    top_k=top_k,
                    enable_expansion=enable_expansion,
                    enable_reranking=enable_reranking,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma
                )
                
                st.session_state.search_results = results
                st.session_state.search_time = time.time() - start_time
        
        # Display results
        if st.session_state.search_results:
            st.markdown("---")
            st.subheader(f"📄 Search Results ({len(st.session_state.search_results)} documents)")
            
            for i, result in enumerate(st.session_state.search_results, 1):
                with st.container():
                    # Result header
                    col1, col2 = st.columns([4, 1])
                    with col1:
                        st.markdown(f"### {i}. {result['title']}")
                    with col2:
                        st.metric("Score", f"{result['score']:.4f}")
                    
                    # Snippet with highlighting
                    st.markdown("**Snippet:**")
                    # Convert highlighting markers to HTML
                    highlighted = result['highlighted_snippet']
                    highlighted = highlighted.replace('**', '<mark style="background-color: #ffeb3b;">')
                    highlighted = highlighted.replace('**', '</mark>')
                    highlighted = highlighted.replace('<<', '<mark style="background-color: #4caf50; color: white;">')
                    highlighted = highlighted.replace('>>', '</mark>')
                    st.markdown(highlighted, unsafe_allow_html=True)
                    
                    # Expandable full content
                    with st.expander("View full content"):
                        st.write(result['content'])
                        if result['metadata']:
                            st.json(result['metadata'])
                    
                    st.markdown("---")
        elif query and search_button:
            st.info("No results found. Try a different query or strategy.")


if __name__ == "__main__":
    main()
