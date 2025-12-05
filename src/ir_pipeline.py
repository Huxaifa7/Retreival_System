"""
End-to-end IR pipeline module for the Enhanced IR System.

This module provides a unified pipeline class that orchestrates all components
of the information retrieval system, from data ingestion through retrieval
and reranking, with comprehensive error handling and logging.
"""

import logging
import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Any
from src.models import Article, ProcessedDocument, SearchResult
from src.data_ingestion import DataIngestion
from src.text_preprocessing import TextPreprocessor
from src.boolean_index import BooleanIndex
from src.tfidf_index import TFIDFIndex
from src.bm25_index import BM25Index
from src.embedding_index import EmbeddingIndex
from src.query_processor import QueryProcessor
from src.retrieval_engine import RetrievalEngine
from src.hybrid_ranker import HybridRanker
from src.reranker import Reranker
from src.config_loader import ConfigLoader


class IRPipeline:
    """
    End-to-end information retrieval pipeline.
    
    Orchestrates all components of the IR system including data ingestion,
    preprocessing, indexing, query processing, retrieval, hybrid ranking,
    and reranking. Provides a unified interface for the complete IR workflow.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the IR pipeline.
        
        Args:
            config_path: Path to configuration file (YAML). If None, uses defaults.
        """
        # Set up logging
        self._setup_logging()
        
        # Load configuration
        self.logger.info("Loading configuration...")
        try:
            if config_path:
                config_loader = ConfigLoader(config_path)
                self.config = config_loader.get_all()
            else:
                config_loader = ConfigLoader.create_default()
                self.config = config_loader.get_all()
            self.logger.info("Configuration loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load configuration: {e}")
            self.logger.info("Using default configuration")
            config_loader = ConfigLoader.create_default()
            self.config = config_loader.get_all()
        
        # Initialize components
        self.data_ingestion: Optional[DataIngestion] = None
        self.preprocessor: Optional[TextPreprocessor] = None
        self.boolean_index: Optional[BooleanIndex] = None
        self.tfidf_index: Optional[TFIDFIndex] = None
        self.bm25_index: Optional[BM25Index] = None
        self.embedding_index: Optional[EmbeddingIndex] = None
        self.query_processor: Optional[QueryProcessor] = None
        self.retrieval_engine: Optional[RetrievalEngine] = None
        self.hybrid_ranker: Optional[HybridRanker] = None
        self.reranker: Optional[Reranker] = None
        
        # Data storage
        self.articles: List[Article] = []
        self.processed_documents: Dict[int, ProcessedDocument] = {}
        
        # Pipeline state
        self.is_initialized = False
        self.is_indexed = False
    
    def _setup_logging(self):
        """Set up logging configuration."""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler('ir_pipeline.log')
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def initialize(self):
        """
        Initialize all pipeline components.
        
        Creates instances of all required components based on configuration.
        
        Raises:
            RuntimeError: If initialization fails
        """
        try:
            self.logger.info("Initializing pipeline components...")
            
            # Initialize data ingestion
            self.data_ingestion = DataIngestion()
            self.logger.info("Data ingestion initialized")
            
            # Initialize text preprocessor
            use_spacy = self.config.get('preprocessing', {}).get('use_spacy', False)
            self.preprocessor = TextPreprocessor(use_spacy=use_spacy)
            self.logger.info(f"Text preprocessor initialized (spaCy: {use_spacy})")
            
            # Initialize indices
            self.boolean_index = BooleanIndex()
            self.logger.info("Boolean index initialized")
            
            entity_boost = self.config.get('indexing', {}).get('entity_boost_factor', 2.0)
            self.tfidf_index = TFIDFIndex(entity_boost_factor=entity_boost)
            self.logger.info(f"TF-IDF index initialized (entity boost: {entity_boost})")
            
            bm25_k1 = self.config.get('indexing', {}).get('bm25_k1', 1.5)
            bm25_b = self.config.get('indexing', {}).get('bm25_b', 0.75)
            self.bm25_index = BM25Index(k1=bm25_k1, b=bm25_b)
            self.logger.info(f"BM25 index initialized (k1: {bm25_k1}, b: {bm25_b})")
            
            use_embeddings = self.config.get('indexing', {}).get('use_embeddings', True)
            if use_embeddings:
                model_name = self.config.get('indexing', {}).get('embedding_model', 'all-MiniLM-L6-v2')
                self.embedding_index = EmbeddingIndex(model_name=model_name)
                self.logger.info(f"Embedding index initialized (model: {model_name})")
            else:
                self.logger.info("Embedding index disabled")
            
            # Initialize query processor
            self.query_processor = QueryProcessor(
                preprocessor=self.preprocessor,
                tfidf_index=self.tfidf_index,
                embedding_index=self.embedding_index
            )
            self.logger.info("Query processor initialized")
            
            # Initialize retrieval engine
            self.retrieval_engine = RetrievalEngine(
                boolean_index=self.boolean_index,
                tfidf_index=self.tfidf_index,
                bm25_index=self.bm25_index,
                embedding_index=self.embedding_index
            )
            self.logger.info("Retrieval engine initialized")
            
            # Initialize hybrid ranker
            alpha = self.config.get('hybrid_weights', {}).get('alpha', 0.4)
            beta = self.config.get('hybrid_weights', {}).get('beta', 0.3)
            gamma = self.config.get('hybrid_weights', {}).get('gamma', 0.3)
            self.hybrid_ranker = HybridRanker(alpha=alpha, beta=beta, gamma=gamma)
            self.logger.info(f"Hybrid ranker initialized (α: {alpha}, β: {beta}, γ: {gamma})")
            
            self.is_initialized = True
            self.logger.info("Pipeline initialization complete")
            
        except Exception as e:
            self.logger.error(f"Pipeline initialization failed: {e}", exc_info=True)
            raise RuntimeError(f"Failed to initialize pipeline: {e}")
    
    def ingest_data(self, file_path: str, format: str = 'auto') -> int:
        """
        Ingest articles from a file.
        
        Args:
            file_path: Path to the data file (CSV or JSON)
            format: File format ('csv', 'json', or 'auto' to detect)
            
        Returns:
            Number of articles successfully ingested
            
        Raises:
            RuntimeError: If pipeline not initialized or ingestion fails
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            self.logger.info(f"Ingesting data from {file_path}...")
            
            # Load articles
            self.articles = self.data_ingestion.load_articles(file_path, format=format)
            self.logger.info(f"Loaded {len(self.articles)} articles")
            
            # Save raw data for reproducibility
            output_dir = Path('data/processed')
            output_dir.mkdir(parents=True, exist_ok=True)
            output_path = output_dir / 'ingested_articles.json'
            self.data_ingestion.save_raw_data(self.articles, str(output_path))
            self.logger.info(f"Raw data saved to {output_path}")
            
            return len(self.articles)
            
        except Exception as e:
            self.logger.error(f"Data ingestion failed: {e}", exc_info=True)
            raise RuntimeError(f"Failed to ingest data: {e}")
    
    def preprocess_documents(self) -> int:
        """
        Preprocess all ingested articles.
        
        Applies text preprocessing pipeline to all articles and creates
        ProcessedDocument objects.
        
        Returns:
            Number of documents successfully preprocessed
            
        Raises:
            RuntimeError: If no articles have been ingested or preprocessing fails
        """
        if not self.articles:
            raise RuntimeError("No articles to preprocess. Call ingest_data() first.")
        
        try:
            self.logger.info("Preprocessing documents...")
            self.processed_documents = {}
            
            for article in self.articles:
                try:
                    # Preprocess content
                    tokens = self.preprocessor.preprocess(article.content)
                    lemmas = tokens  # Already lemmatized in preprocess
                    
                    # Extract entities
                    entities = self.preprocessor.extract_entities(article.content)
                    
                    # Extract n-grams
                    ngrams = []
                    ngram_range = self.config.get('preprocessing', {}).get('ngram_range', [1, 3])
                    for n in range(ngram_range[0], ngram_range[1] + 1):
                        if n > 1:  # Skip unigrams
                            ngrams.extend(self.preprocessor.extract_ngrams(tokens, n))
                    
                    # Create ProcessedDocument
                    processed_doc = ProcessedDocument(
                        id=article.id,
                        tokens=tokens,
                        lemmas=lemmas,
                        entities=entities,
                        ngrams=ngrams,
                        original=article
                    )
                    
                    self.processed_documents[article.id] = processed_doc
                    
                except Exception as e:
                    self.logger.warning(f"Failed to preprocess article {article.id}: {e}")
                    continue
            
            self.logger.info(f"Preprocessed {len(self.processed_documents)} documents")
            return len(self.processed_documents)
            
        except Exception as e:
            self.logger.error(f"Document preprocessing failed: {e}", exc_info=True)
            raise RuntimeError(f"Failed to preprocess documents: {e}")
    
    def build_indices(self) -> Dict[str, bool]:
        """
        Build all search indices.
        
        Builds Boolean, TF-IDF, BM25, and embedding indices from
        preprocessed documents.
        
        Returns:
            Dictionary mapping index names to build success status
            
        Raises:
            RuntimeError: If no preprocessed documents available
        """
        if not self.processed_documents:
            raise RuntimeError("No preprocessed documents. Call preprocess_documents() first.")
        
        results = {}
        documents_list = list(self.processed_documents.values())
        
        try:
            # Build Boolean index
            self.logger.info("Building Boolean index...")
            try:
                self.boolean_index.build(documents_list)
                results['boolean'] = True
                self.logger.info("Boolean index built successfully")
            except Exception as e:
                self.logger.error(f"Failed to build Boolean index: {e}")
                results['boolean'] = False
            
            # Build TF-IDF index
            self.logger.info("Building TF-IDF index...")
            try:
                self.tfidf_index.build(documents_list)
                results['tfidf'] = True
                self.logger.info("TF-IDF index built successfully")
            except Exception as e:
                self.logger.error(f"Failed to build TF-IDF index: {e}")
                results['tfidf'] = False
            
            # Build BM25 index
            self.logger.info("Building BM25 index...")
            try:
                self.bm25_index.build(documents_list)
                results['bm25'] = True
                self.logger.info("BM25 index built successfully")
            except Exception as e:
                self.logger.error(f"Failed to build BM25 index: {e}")
                results['bm25'] = False
            
            # Build embedding index if enabled
            if self.embedding_index is not None:
                self.logger.info("Building embedding index...")
                try:
                    self.embedding_index.build(documents_list)
                    results['embedding'] = True
                    self.logger.info("Embedding index built successfully")
                except Exception as e:
                    self.logger.error(f"Failed to build embedding index: {e}")
                    results['embedding'] = False
            else:
                results['embedding'] = False
            
            # Initialize reranker if embedding index is available
            if self.embedding_index is not None and results.get('embedding', False):
                self.reranker = Reranker(self.embedding_index, self.processed_documents)
                self.logger.info("Reranker initialized")
            
            self.is_indexed = all(results.values())
            self.logger.info(f"Index building complete. Success: {results}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Index building failed: {e}", exc_info=True)
            raise RuntimeError(f"Failed to build indices: {e}")
    
    def search(
        self,
        query: str,
        strategy: str = 'hybrid',
        k: int = 10,
        enable_expansion: bool = False,
        enable_reranking: bool = True
    ) -> List[SearchResult]:
        """
        Execute a search query using the specified strategy.
        
        Args:
            query: Search query string
            strategy: Retrieval strategy ('boolean', 'tfidf', 'bm25', 'embedding', 'hybrid')
            k: Number of results to return
            enable_expansion: Whether to apply query expansion
            enable_reranking: Whether to apply reranking to results
            
        Returns:
            List of SearchResult objects
            
        Raises:
            RuntimeError: If pipeline not ready or search fails
            ValueError: If strategy is invalid
        """
        if not self.is_indexed:
            raise RuntimeError("Indices not built. Call build_indices() first.")
        
        valid_strategies = ['boolean', 'tfidf', 'bm25', 'embedding', 'hybrid']
        if strategy not in valid_strategies:
            raise ValueError(f"Invalid strategy: {strategy}. Must be one of {valid_strategies}")
        
        try:
            self.logger.info(f"Executing {strategy} search for query: '{query}'")
            
            # Process query
            processed_query = self.query_processor.process_and_expand(
                query,
                enable_expansion=enable_expansion
            )
            self.logger.debug(f"Query tokens: {processed_query.tokens}")
            
            # Execute retrieval based on strategy
            if strategy == 'boolean':
                results = self._boolean_search(processed_query, k)
            elif strategy == 'tfidf':
                results = self._tfidf_search(processed_query, k)
            elif strategy == 'bm25':
                results = self._bm25_search(processed_query, k)
            elif strategy == 'embedding':
                results = self._embedding_search(processed_query, k)
            elif strategy == 'hybrid':
                results = self._hybrid_search(processed_query, k)
            
            self.logger.info(f"Retrieved {len(results)} results")
            
            # Apply reranking if enabled and available
            if enable_reranking and self.reranker is not None and len(results) > 0:
                self.logger.info("Applying reranking...")
                results = self._rerank_results(results, processed_query, k)
            
            # Convert to SearchResult objects
            search_results = self._create_search_results(results, processed_query)
            
            self.logger.info(f"Search complete. Returning {len(search_results)} results")
            return search_results
            
        except Exception as e:
            self.logger.error(f"Search failed: {e}", exc_info=True)
            raise RuntimeError(f"Search failed: {e}")
    
    def _boolean_search(self, processed_query, k: int) -> List[Tuple[int, float]]:
        """Execute Boolean search."""
        query_terms = self.query_processor.to_boolean(processed_query)
        return self.retrieval_engine.boolean_search(query_terms, operator="OR")[:k]
    
    def _tfidf_search(self, processed_query, k: int) -> List[Tuple[int, float]]:
        """Execute TF-IDF search."""
        query_terms = processed_query.lemmas + processed_query.expanded_terms
        return self.retrieval_engine.tfidf_search(query_terms, k=k)
    
    def _bm25_search(self, processed_query, k: int) -> List[Tuple[int, float]]:
        """Execute BM25 search."""
        query_terms = self.query_processor.to_bm25_terms(processed_query)
        return self.retrieval_engine.bm25_search(query_terms, k=k)
    
    def _embedding_search(self, processed_query, k: int) -> List[Tuple[int, float]]:
        """Execute embedding-based search."""
        return self.retrieval_engine.embedding_search(processed_query.original, k=k)
    
    def _hybrid_search(self, processed_query, k: int) -> List[Tuple[int, float]]:
        """Execute hybrid search combining multiple strategies."""
        # Get results from each strategy
        bm25_results = self._bm25_search(processed_query, k=50)
        tfidf_results = self._tfidf_search(processed_query, k=50)
        
        # Get embedding results if available
        if self.embedding_index is not None:
            embedding_results = self._embedding_search(processed_query, k=50)
        else:
            embedding_results = []
        
        # Combine using hybrid ranker
        return self.hybrid_ranker.hybrid_search(
            bm25_results,
            tfidf_results,
            embedding_results,
            k=k
        )
    
    def _rerank_results(
        self,
        results: List[Tuple[int, float]],
        processed_query,
        k: int
    ) -> List[Tuple[int, float]]:
        """Apply reranking to results."""
        query_embedding = self.query_processor.to_embedding(processed_query)
        if query_embedding is None:
            return results
        
        top_n = min(20, len(results))
        return self.reranker.rerank(results, query_embedding, top_n=top_n)
    
    def _create_search_results(
        self,
        results: List[Tuple[int, float]],
        processed_query
    ) -> List[SearchResult]:
        """Convert retrieval results to SearchResult objects."""
        search_results = []
        
        for doc_id, score in results:
            if doc_id not in self.processed_documents:
                continue
            
            doc = self.processed_documents[doc_id]
            article = doc.original
            
            # Generate snippet
            if self.reranker is not None:
                snippet = self.reranker.generate_snippet(
                    article.content,
                    processed_query.tokens,
                    max_length=200
                )
                highlighted = self.reranker.highlight_terms(
                    snippet,
                    processed_query.tokens,
                    doc.entities
                )
            else:
                # Simple snippet without reranker
                snippet = article.content[:200] + "..." if len(article.content) > 200 else article.content
                highlighted = snippet
            
            search_result = SearchResult(
                doc_id=doc_id,
                score=score,
                title=article.title,
                snippet=highlighted,
                highlighted_entities=doc.entities
            )
            
            search_results.append(search_result)
        
        return search_results
    
    def save_indices(self, output_dir: str = 'data/indices'):
        """
        Save all indices to disk for later loading.
        
        Args:
            output_dir: Directory to save indices
            
        Raises:
            RuntimeError: If indices not built or save fails
        """
        if not self.is_indexed:
            raise RuntimeError("Indices not built. Call build_indices() first.")
        
        try:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)
            
            self.logger.info(f"Saving indices to {output_dir}...")
            
            # Save each index
            if self.boolean_index:
                self.boolean_index.save(str(output_path / 'boolean_index.pkl'))
            if self.tfidf_index:
                self.tfidf_index.save(str(output_path / 'tfidf_index.pkl'))
            if self.bm25_index:
                self.bm25_index.save(str(output_path / 'bm25_index.pkl'))
            if self.embedding_index:
                self.embedding_index.save(str(output_path / 'embedding_index.pkl'))
            
            # Save processed documents
            import pickle
            with open(output_path / 'processed_documents.pkl', 'wb') as f:
                pickle.dump(self.processed_documents, f)
            
            self.logger.info("Indices saved successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to save indices: {e}", exc_info=True)
            raise RuntimeError(f"Failed to save indices: {e}")
    
    def load_indices(self, input_dir: str = 'data/indices'):
        """
        Load previously saved indices from disk.
        
        Args:
            input_dir: Directory containing saved indices
            
        Raises:
            RuntimeError: If pipeline not initialized or load fails
        """
        if not self.is_initialized:
            raise RuntimeError("Pipeline not initialized. Call initialize() first.")
        
        try:
            input_path = Path(input_dir)
            if not input_path.exists():
                raise FileNotFoundError(f"Index directory not found: {input_dir}")
            
            self.logger.info(f"Loading indices from {input_dir}...")
            
            # Load each index
            if (input_path / 'boolean_index.pkl').exists():
                self.boolean_index.load(str(input_path / 'boolean_index.pkl'))
            if (input_path / 'tfidf_index.pkl').exists():
                self.tfidf_index.load(str(input_path / 'tfidf_index.pkl'))
            if (input_path / 'bm25_index.pkl').exists():
                self.bm25_index.load(str(input_path / 'bm25_index.pkl'))
            if self.embedding_index and (input_path / 'embedding_index.pkl').exists():
                self.embedding_index.load(str(input_path / 'embedding_index.pkl'))
            
            # Load processed documents
            import pickle
            with open(input_path / 'processed_documents.pkl', 'rb') as f:
                self.processed_documents = pickle.load(f)
            
            # Initialize reranker if embedding index is available
            if self.embedding_index is not None:
                self.reranker = Reranker(self.embedding_index, self.processed_documents)
            
            self.is_indexed = True
            self.logger.info("Indices loaded successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to load indices: {e}", exc_info=True)
            raise RuntimeError(f"Failed to load indices: {e}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get pipeline statistics.
        
        Returns:
            Dictionary containing pipeline statistics
        """
        stats = {
            'initialized': self.is_initialized,
            'indexed': self.is_indexed,
            'num_articles': len(self.articles),
            'num_processed_documents': len(self.processed_documents),
            'indices': {
                'boolean': self.boolean_index is not None and len(self.boolean_index.doc_ids) > 0,
                'tfidf': self.tfidf_index is not None and self.tfidf_index.tfidf_matrix is not None,
                'bm25': self.bm25_index is not None and self.bm25_index.bm25 is not None,
                'embedding': self.embedding_index is not None and self.embedding_index.faiss_index is not None
            }
        }
        
        return stats
