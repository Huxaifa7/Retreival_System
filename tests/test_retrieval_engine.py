"""
Tests for the RetrievalEngine module.

Tests the unified retrieval interface for Boolean, TF-IDF, BM25,
and embedding-based search strategies.
"""

import pytest
from src.retrieval_engine import RetrievalEngine
from src.boolean_index import BooleanIndex
from src.tfidf_index import TFIDFIndex
from src.bm25_index import BM25Index
from src.embedding_index import EmbeddingIndex
from src.models import Article, ProcessedDocument, Entity


@pytest.fixture
def sample_articles():
    """Create sample articles for testing."""
    return [
        Article(
            id=1,
            title="Python Programming",
            content="Python is a high-level programming language",
            metadata={},
            raw_text="Python is a high-level programming language"
        ),
        Article(
            id=2,
            title="Machine Learning",
            content="Machine learning is a subset of artificial intelligence",
            metadata={},
            raw_text="Machine learning is a subset of artificial intelligence"
        ),
        Article(
            id=3,
            title="Data Science",
            content="Data science combines statistics and programming",
            metadata={},
            raw_text="Data science combines statistics and programming"
        )
    ]


@pytest.fixture
def sample_processed_docs(sample_articles):
    """Create sample processed documents for testing."""
    return [
        ProcessedDocument(
            id=1,
            tokens=["python", "is", "a", "high", "level", "programming", "language"],
            lemmas=["python", "be", "a", "high", "level", "programming", "language"],
            entities=[Entity(text="Python", label="PRODUCT", start=0, end=6)],
            ngrams=["high level", "programming language"],
            original=sample_articles[0]
        ),
        ProcessedDocument(
            id=2,
            tokens=["machine", "learning", "is", "a", "subset", "of", "artificial", "intelligence"],
            lemmas=["machine", "learning", "be", "a", "subset", "of", "artificial", "intelligence"],
            entities=[],
            ngrams=["machine learning", "artificial intelligence"],
            original=sample_articles[1]
        ),
        ProcessedDocument(
            id=3,
            tokens=["data", "science", "combines", "statistics", "and", "programming"],
            lemmas=["data", "science", "combine", "statistic", "and", "programming"],
            entities=[],
            ngrams=["data science"],
            original=sample_articles[2]
        )
    ]


@pytest.fixture
def boolean_index(sample_processed_docs):
    """Create and build a Boolean index."""
    index = BooleanIndex()
    index.build(sample_processed_docs)
    return index


@pytest.fixture
def tfidf_index(sample_processed_docs):
    """Create and build a TF-IDF index."""
    index = TFIDFIndex()
    index.build(sample_processed_docs)
    return index


@pytest.fixture
def bm25_index(sample_processed_docs):
    """Create and build a BM25 index."""
    index = BM25Index()
    index.build(sample_processed_docs)
    return index


@pytest.fixture
def embedding_index(sample_processed_docs):
    """Create and build an embedding index."""
    index = EmbeddingIndex(model_name="all-MiniLM-L6-v2")
    index.build(sample_processed_docs)
    return index


@pytest.fixture
def retrieval_engine(boolean_index, tfidf_index, bm25_index, embedding_index):
    """Create a fully initialized retrieval engine."""
    return RetrievalEngine(
        boolean_index=boolean_index,
        tfidf_index=tfidf_index,
        bm25_index=bm25_index,
        embedding_index=embedding_index
    )


class TestRetrievalEngineInitialization:
    """Test RetrievalEngine initialization."""
    
    def test_init_with_all_indices(self, boolean_index, tfidf_index, bm25_index, embedding_index):
        """Test initialization with all index types."""
        engine = RetrievalEngine(
            boolean_index=boolean_index,
            tfidf_index=tfidf_index,
            bm25_index=bm25_index,
            embedding_index=embedding_index
        )
        
        assert engine.boolean_index is boolean_index
        assert engine.tfidf_index is tfidf_index
        assert engine.bm25_index is bm25_index
        assert engine.embedding_index is embedding_index
    
    def test_init_with_partial_indices(self, boolean_index):
        """Test initialization with only some indices."""
        engine = RetrievalEngine(boolean_index=boolean_index)
        
        assert engine.boolean_index is boolean_index
        assert engine.tfidf_index is None
        assert engine.bm25_index is None
        assert engine.embedding_index is None
    
    def test_init_with_no_indices(self):
        """Test initialization with no indices."""
        engine = RetrievalEngine()
        
        assert engine.boolean_index is None
        assert engine.tfidf_index is None
        assert engine.bm25_index is None
        assert engine.embedding_index is None


class TestBooleanSearch:
    """Test Boolean search functionality."""
    
    def test_boolean_search_and_operator(self, retrieval_engine):
        """Test Boolean search with AND operator."""
        query_terms = ["programming", "language"]
        results = retrieval_engine.boolean_search(query_terms, operator="AND")
        
        # Should return documents containing both terms
        assert len(results) > 0
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        assert all(score == 1.0 for _, score in results)
        
        # Document 1 contains both "programming" and "language"
        doc_ids = [doc_id for doc_id, _ in results]
        assert 1 in doc_ids
    
    def test_boolean_search_or_operator(self, retrieval_engine):
        """Test Boolean search with OR operator."""
        query_terms = ["python", "machine"]
        results = retrieval_engine.boolean_search(query_terms, operator="OR")
        
        # Should return documents containing either term
        assert len(results) >= 2
        doc_ids = [doc_id for doc_id, _ in results]
        assert 1 in doc_ids  # Contains "python"
        assert 2 in doc_ids  # Contains "machine"
    
    def test_boolean_search_not_operator(self, retrieval_engine):
        """Test Boolean search with NOT operator."""
        query_terms = ["python"]
        results = retrieval_engine.boolean_search(query_terms, operator="NOT")
        
        # Should return documents NOT containing "python"
        doc_ids = [doc_id for doc_id, _ in results]
        assert 1 not in doc_ids  # Document 1 contains "python"
        assert len(doc_ids) >= 2  # Should have other documents
    
    def test_boolean_search_no_results(self, retrieval_engine):
        """Test Boolean search with no matching documents."""
        query_terms = ["nonexistent", "terms"]
        results = retrieval_engine.boolean_search(query_terms, operator="AND")
        
        assert len(results) == 0
    
    def test_boolean_search_without_index(self):
        """Test Boolean search raises error when index not initialized."""
        engine = RetrievalEngine()
        
        with pytest.raises(ValueError, match="Boolean index not initialized"):
            engine.boolean_search(["test"])


class TestTFIDFSearch:
    """Test TF-IDF search functionality."""
    
    def test_tfidf_search_basic(self, retrieval_engine):
        """Test basic TF-IDF search."""
        query_terms = ["programming", "language"]
        results = retrieval_engine.tfidf_search(query_terms, k=10)
        
        # Should return ranked results
        assert len(results) > 0
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        
        # Scores should be in descending order
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)
        
        # Scores should be in valid range [0, 1] for cosine similarity
        assert all(0.0 <= score <= 1.0 for score in scores)
    
    def test_tfidf_search_ranking_order(self, retrieval_engine):
        """Test that TF-IDF results are properly ranked."""
        query_terms = ["programming"]
        results = retrieval_engine.tfidf_search(query_terms, k=10)
        
        # Results should be sorted by score descending
        scores = [score for _, score in results]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]
    
    def test_tfidf_search_with_k_limit(self, retrieval_engine):
        """Test TF-IDF search respects k parameter."""
        query_terms = ["programming"]
        results = retrieval_engine.tfidf_search(query_terms, k=2)
        
        assert len(results) <= 2
    
    def test_tfidf_search_with_boosting(self, retrieval_engine):
        """Test TF-IDF search with entity boosting."""
        query_terms = ["python"]
        results_boosted = retrieval_engine.tfidf_search(query_terms, use_boosted=True)
        results_unboosted = retrieval_engine.tfidf_search(query_terms, use_boosted=False)
        
        # Both should return results
        assert len(results_boosted) > 0
        assert len(results_unboosted) > 0
    
    def test_tfidf_search_without_index(self):
        """Test TF-IDF search raises error when index not initialized."""
        engine = RetrievalEngine()
        
        with pytest.raises(ValueError, match="TF-IDF index not initialized"):
            engine.tfidf_search(["test"])


class TestBM25Search:
    """Test BM25 search functionality."""
    
    def test_bm25_search_basic(self, retrieval_engine):
        """Test basic BM25 search."""
        query_terms = ["programming", "language"]
        results = retrieval_engine.bm25_search(query_terms, k=10)
        
        # Should return ranked results
        assert len(results) > 0
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        
        # Scores should be in descending order
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)
        
        # BM25 scores should be non-negative
        assert all(score >= 0.0 for score in scores)
    
    def test_bm25_search_ranking_order(self, retrieval_engine):
        """Test that BM25 results are properly ranked."""
        query_terms = ["programming"]
        results = retrieval_engine.bm25_search(query_terms, k=10)
        
        # Results should be sorted by score descending
        scores = [score for _, score in results]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]
    
    def test_bm25_search_with_k_limit(self, retrieval_engine):
        """Test BM25 search respects k parameter."""
        query_terms = ["programming"]
        results = retrieval_engine.bm25_search(query_terms, k=2)
        
        assert len(results) <= 2
    
    def test_bm25_search_empty_query(self, retrieval_engine):
        """Test BM25 search with empty query."""
        results = retrieval_engine.bm25_search([], k=10)
        
        assert len(results) == 0
    
    def test_bm25_search_without_index(self):
        """Test BM25 search raises error when index not initialized."""
        engine = RetrievalEngine()
        
        with pytest.raises(ValueError, match="BM25 index not initialized"):
            engine.bm25_search(["test"])


class TestEmbeddingSearch:
    """Test embedding-based search functionality."""
    
    def test_embedding_search_basic(self, retrieval_engine):
        """Test basic embedding search."""
        query_text = "programming language"
        results = retrieval_engine.embedding_search(query_text, k=10)
        
        # Should return ranked results
        assert len(results) > 0
        assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
        
        # Scores should be in descending order
        scores = [score for _, score in results]
        assert scores == sorted(scores, reverse=True)
        
        # Cosine similarity scores should be in valid range
        assert all(-1.0 <= score <= 1.0 for score in scores)
    
    def test_embedding_search_ranking_order(self, retrieval_engine):
        """Test that embedding results are properly ranked."""
        query_text = "programming"
        results = retrieval_engine.embedding_search(query_text, k=10)
        
        # Results should be sorted by score descending
        scores = [score for _, score in results]
        for i in range(len(scores) - 1):
            assert scores[i] >= scores[i + 1]
    
    def test_embedding_search_with_k_limit(self, retrieval_engine):
        """Test embedding search respects k parameter."""
        query_text = "programming"
        results = retrieval_engine.embedding_search(query_text, k=2)
        
        assert len(results) <= 2
    
    def test_embedding_search_semantic_similarity(self, retrieval_engine):
        """Test that embedding search finds semantically similar documents."""
        # Query about programming should find programming-related documents
        query_text = "coding and software development"
        results = retrieval_engine.embedding_search(query_text, k=3)
        
        # Should return results
        assert len(results) > 0
        
        # Document 1 (about Python programming) should be relevant
        doc_ids = [doc_id for doc_id, _ in results]
        assert 1 in doc_ids or 3 in doc_ids  # Programming or data science
    
    def test_embedding_search_without_index(self):
        """Test embedding search raises error when index not initialized."""
        engine = RetrievalEngine()
        
        with pytest.raises(ValueError, match="Embedding index not initialized"):
            engine.embedding_search("test")


class TestMultipleStrategies:
    """Test using multiple retrieval strategies together."""
    
    def test_compare_strategies(self, retrieval_engine):
        """Test that different strategies can be used on the same query."""
        query_terms = ["programming"]
        query_text = "programming"
        
        # Execute all strategies
        boolean_results = retrieval_engine.boolean_search(query_terms, operator="OR")
        tfidf_results = retrieval_engine.tfidf_search(query_terms, k=10)
        bm25_results = retrieval_engine.bm25_search(query_terms, k=10)
        embedding_results = retrieval_engine.embedding_search(query_text, k=10)
        
        # All should return results
        assert len(boolean_results) > 0
        assert len(tfidf_results) > 0
        assert len(bm25_results) > 0
        assert len(embedding_results) > 0
        
        # All should return tuples of (doc_id, score)
        for results in [boolean_results, tfidf_results, bm25_results, embedding_results]:
            assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
    
    def test_strategies_find_relevant_docs(self, retrieval_engine):
        """Test that all strategies find relevant documents."""
        query_terms = ["programming"]
        query_text = "programming"
        
        # Execute all strategies
        boolean_results = retrieval_engine.boolean_search(query_terms, operator="OR")
        tfidf_results = retrieval_engine.tfidf_search(query_terms, k=10)
        bm25_results = retrieval_engine.bm25_search(query_terms, k=10)
        embedding_results = retrieval_engine.embedding_search(query_text, k=10)
        
        # Extract doc IDs
        boolean_docs = {doc_id for doc_id, _ in boolean_results}
        tfidf_docs = {doc_id for doc_id, _ in tfidf_results}
        bm25_docs = {doc_id for doc_id, _ in bm25_results}
        embedding_docs = {doc_id for doc_id, _ in embedding_results}
        
        # Documents 1 and 3 contain "programming"
        # All strategies should find at least one of them
        relevant_docs = {1, 3}
        assert len(boolean_docs & relevant_docs) > 0
        assert len(tfidf_docs & relevant_docs) > 0
        assert len(bm25_docs & relevant_docs) > 0
        # Embedding might find different semantically related docs
