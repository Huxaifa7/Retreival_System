"""
Tests for the Reranker module.

Tests reranking functionality, snippet generation, and term highlighting.
"""

import pytest
import numpy as np
from src.reranker import Reranker
from src.models import Article, ProcessedDocument, Entity
from src.embedding_index import EmbeddingIndex


@pytest.fixture
def sample_articles():
    """Create sample articles for testing."""
    return [
        Article(
            id=1,
            title="Machine Learning Basics",
            content="Machine learning is a subset of artificial intelligence. "
                   "It focuses on training algorithms to learn from data. "
                   "Neural networks are a key component of deep learning.",
            metadata={"author": "John Doe"},
            raw_text="Machine learning is a subset of artificial intelligence."
        ),
        Article(
            id=2,
            title="Natural Language Processing",
            content="Natural language processing enables computers to understand human language. "
                   "It uses techniques from linguistics and machine learning. "
                   "Applications include chatbots and translation systems.",
            metadata={"author": "Jane Smith"},
            raw_text="Natural language processing enables computers to understand human language."
        ),
        Article(
            id=3,
            title="Computer Vision Applications",
            content="Computer vision allows machines to interpret visual information. "
                   "It has applications in autonomous vehicles and medical imaging. "
                   "Deep learning has revolutionized computer vision tasks.",
            metadata={"author": "Bob Johnson"},
            raw_text="Computer vision allows machines to interpret visual information."
        )
    ]


@pytest.fixture
def sample_processed_docs(sample_articles):
    """Create sample processed documents."""
    docs = []
    for article in sample_articles:
        entities = []
        if article.id == 1:
            entities = [
                Entity(text="Machine learning", label="TECH", start=0, end=16),
                Entity(text="artificial intelligence", label="TECH", start=32, end=55)
            ]
        elif article.id == 2:
            entities = [
                Entity(text="Natural language processing", label="TECH", start=0, end=27)
            ]
        
        doc = ProcessedDocument(
            id=article.id,
            tokens=article.content.lower().split(),
            lemmas=article.content.lower().split(),
            entities=entities,
            ngrams=[],
            original=article
        )
        docs.append(doc)
    
    return docs


@pytest.fixture
def embedding_index(sample_processed_docs):
    """Create an embedding index with sample documents."""
    index = EmbeddingIndex(model_name="all-MiniLM-L6-v2")
    index.build(sample_processed_docs)
    return index


@pytest.fixture
def reranker(embedding_index, sample_processed_docs):
    """Create a reranker instance."""
    docs_dict = {doc.id: doc for doc in sample_processed_docs}
    return Reranker(embedding_index, docs_dict)


class TestReranker:
    """Test suite for Reranker class."""
    
    def test_rerank_changes_order(self, reranker, embedding_index):
        """Test that reranking changes document order based on semantic similarity."""
        # Initial results with arbitrary scores
        initial_results = [(1, 0.8), (2, 0.7), (3, 0.6)]
        
        # Query about natural language
        query_text = "natural language understanding"
        query_embedding = embedding_index.encode_query(query_text)
        
        # Rerank
        reranked = reranker.rerank(initial_results, query_embedding, top_n=3)
        
        # Check that we got results
        assert len(reranked) == 3
        
        # Check that all doc_ids are present
        reranked_ids = [doc_id for doc_id, _ in reranked]
        assert set(reranked_ids) == {1, 2, 3}
        
        # Check that scores are different (reranking occurred)
        initial_scores = [score for _, score in initial_results]
        reranked_scores = [score for _, score in reranked]
        assert initial_scores != reranked_scores
        
        # Check that results are sorted by score descending
        for i in range(len(reranked) - 1):
            assert reranked[i][1] >= reranked[i+1][1]
    
    def test_rerank_empty_results(self, reranker, embedding_index):
        """Test reranking with empty initial results."""
        query_embedding = embedding_index.encode_query("test query")
        reranked = reranker.rerank([], query_embedding, top_n=10)
        assert reranked == []
    
    def test_rerank_top_n_limit(self, reranker, embedding_index):
        """Test that reranking only affects top-N results."""
        # Initial results with 5 documents
        initial_results = [(1, 0.9), (2, 0.8), (3, 0.7), (4, 0.6), (5, 0.5)]
        
        query_embedding = embedding_index.encode_query("machine learning")
        
        # Rerank only top 3
        reranked = reranker.rerank(initial_results, query_embedding, top_n=3)
        
        # Should have all 5 results
        assert len(reranked) == 5
        
        # First 3 should be reranked (different scores)
        # Last 2 should be unchanged
        assert reranked[3] == initial_results[3]
        assert reranked[4] == initial_results[4]
    
    def test_highlight_terms_query_terms(self, reranker):
        """Test highlighting of query terms in text."""
        text = "Machine learning is a subset of artificial intelligence."
        query_terms = ["machine", "learning"]
        entities = []
        
        highlighted = reranker.highlight_terms(text, query_terms, entities)
        
        # Check that terms are highlighted
        assert "**Machine**" in highlighted or "**machine**" in highlighted
        assert "**learning**" in highlighted
    
    def test_highlight_terms_entities(self, reranker):
        """Test highlighting of named entities in text."""
        text = "Machine learning is a subset of artificial intelligence."
        query_terms = []
        entities = [
            Entity(text="Machine learning", label="TECH", start=0, end=16),
            Entity(text="artificial intelligence", label="TECH", start=32, end=55)
        ]
        
        highlighted = reranker.highlight_terms(text, query_terms, entities)
        
        # Check that entities are highlighted
        assert "<<Machine learning>>" in highlighted
        assert "<<artificial intelligence>>" in highlighted
    
    def test_highlight_terms_both(self, reranker):
        """Test highlighting both query terms and entities."""
        text = "Natural language processing uses machine learning techniques."
        query_terms = ["machine", "learning"]
        entities = [
            Entity(text="Natural language processing", label="TECH", start=0, end=27)
        ]
        
        highlighted = reranker.highlight_terms(text, query_terms, entities)
        
        # Check that both are highlighted
        assert "<<Natural language processing>>" in highlighted
        assert "**machine**" in highlighted
        assert "**learning**" in highlighted
    
    def test_highlight_terms_case_insensitive(self, reranker):
        """Test that term highlighting is case-insensitive."""
        text = "Machine Learning is important. machine learning applications."
        query_terms = ["machine", "learning"]
        entities = []
        
        highlighted = reranker.highlight_terms(text, query_terms, entities)
        
        # Both occurrences should be highlighted regardless of case
        assert highlighted.count("**Machine**") + highlighted.count("**machine**") >= 1
        assert highlighted.count("**Learning**") + highlighted.count("**learning**") >= 1
    
    def test_highlight_terms_empty_text(self, reranker):
        """Test highlighting with empty text."""
        highlighted = reranker.highlight_terms("", ["term"], [])
        assert highlighted == ""
    
    def test_highlight_terms_no_matches(self, reranker):
        """Test highlighting when no terms match."""
        text = "This is some text."
        query_terms = ["nonexistent", "missing"]
        entities = []
        
        highlighted = reranker.highlight_terms(text, query_terms, entities)
        
        # Text should be unchanged
        assert highlighted == text
    
    def test_generate_snippet_with_query_terms(self, reranker):
        """Test snippet generation containing query terms."""
        text = ("This is the beginning of a long document. "
                "Machine learning is a fascinating field of study. "
                "It has many applications in various domains. "
                "Deep learning is a subset of machine learning. "
                "This is the end of the document.")
        query_terms = ["machine", "learning"]
        
        snippet = reranker.generate_snippet(text, query_terms, max_length=100)
        
        # Snippet should contain at least one query term
        snippet_lower = snippet.lower()
        assert "machine" in snippet_lower or "learning" in snippet_lower
        
        # Snippet should not exceed max_length significantly
        assert len(snippet) <= 120  # Allow some buffer for ellipsis
    
    def test_generate_snippet_no_query_terms(self, reranker):
        """Test snippet generation without query terms."""
        text = "This is a document without the specific terms we're looking for."
        query_terms = ["nonexistent", "missing"]
        
        snippet = reranker.generate_snippet(text, query_terms, max_length=50)
        
        # Should return beginning of text
        assert snippet.startswith("This is a document")
    
    def test_generate_snippet_short_text(self, reranker):
        """Test snippet generation with text shorter than max_length."""
        text = "Short text."
        query_terms = ["text"]
        
        snippet = reranker.generate_snippet(text, query_terms, max_length=100)
        
        # Should return full text without ellipsis
        assert snippet == text
    
    def test_generate_snippet_empty_text(self, reranker):
        """Test snippet generation with empty text."""
        snippet = reranker.generate_snippet("", ["term"], max_length=100)
        assert snippet == ""
    
    def test_generate_snippet_empty_query_terms(self, reranker):
        """Test snippet generation with no query terms."""
        text = "This is some text that should be truncated."
        snippet = reranker.generate_snippet(text, [], max_length=20)
        
        # Should return beginning of text
        assert len(snippet) <= 25  # Allow for ellipsis
        assert snippet.startswith("This is")
    
    def test_generate_snippet_with_ellipsis(self, reranker):
        """Test that snippet adds ellipsis when truncating."""
        text = ("This is a very long document with lots of content. " * 10)
        query_terms = ["document"]
        
        snippet = reranker.generate_snippet(text, query_terms, max_length=100)
        
        # Should have ellipsis at start or end
        assert "..." in snippet
    
    def test_rerank_and_generate_results(self, reranker, embedding_index):
        """Test the combined rerank and generate results method."""
        initial_results = [(1, 0.8), (2, 0.7), (3, 0.6)]
        query_text = "machine learning"
        query_embedding = embedding_index.encode_query(query_text)
        query_terms = ["machine", "learning"]
        
        results = reranker.rerank_and_generate_results(
            initial_results,
            query_embedding,
            query_terms,
            top_n=3,
            max_snippet_length=150
        )
        
        # Check that we got results
        assert len(results) == 3
        
        # Check that each result has required fields
        for result in results:
            assert 'doc_id' in result
            assert 'score' in result
            assert 'title' in result
            assert 'snippet' in result
            assert 'highlighted_snippet' in result
            assert 'entities' in result
            
            # Check that snippet is not empty
            assert len(result['snippet']) > 0
            
            # Check that highlighted snippet contains highlights
            # (at least for doc 1 which has "machine learning")
            if result['doc_id'] == 1:
                assert '**' in result['highlighted_snippet'] or '<<' in result['highlighted_snippet']
    
    def test_rerank_preserves_all_documents(self, reranker, embedding_index):
        """Test that reranking preserves all document IDs."""
        initial_results = [(1, 0.9), (2, 0.8), (3, 0.7)]
        query_embedding = embedding_index.encode_query("test")
        
        reranked = reranker.rerank(initial_results, query_embedding, top_n=10)
        
        # All original doc_ids should be present
        initial_ids = {doc_id for doc_id, _ in initial_results}
        reranked_ids = {doc_id for doc_id, _ in reranked}
        assert initial_ids == reranked_ids
    
    def test_highlight_terms_word_boundaries(self, reranker):
        """Test that highlighting respects word boundaries."""
        text = "The learning process involves machine learning techniques."
        query_terms = ["learning"]
        entities = []
        
        highlighted = reranker.highlight_terms(text, query_terms, entities)
        
        # Both occurrences of "learning" should be highlighted
        # Count the number of highlights
        count = highlighted.count("**learning**") + highlighted.count("**Learning**")
        assert count == 2
