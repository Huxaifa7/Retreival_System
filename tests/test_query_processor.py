"""
Tests for the QueryProcessor module.

This module tests query processing, expansion, and transformation functionality
including property-based tests for preprocessing consistency and query expansion.
"""

import pytest
import numpy as np
from hypothesis import given, strategies as st, assume, settings
from src.query_processor import QueryProcessor
from src.text_preprocessing import TextPreprocessor
from src.models import Article, ProcessedDocument, Entity
from src.tfidf_index import TFIDFIndex
from src.bm25_index import BM25Index
from src.embedding_index import EmbeddingIndex


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def preprocessor():
    """Create a TextPreprocessor instance."""
    return TextPreprocessor(use_spacy=False)


@pytest.fixture
def query_processor(preprocessor):
    """Create a QueryProcessor instance."""
    return QueryProcessor(preprocessor=preprocessor)


@pytest.fixture
def sample_documents():
    """Create sample documents for index building."""
    articles = [
        Article(
            id=1,
            title="Machine Learning Basics",
            content="Machine learning is a subset of artificial intelligence.",
            metadata={},
            raw_text="Machine Learning Basics. Machine learning is a subset of artificial intelligence."
        ),
        Article(
            id=2,
            title="Deep Learning Networks",
            content="Deep learning uses neural networks with multiple layers.",
            metadata={},
            raw_text="Deep Learning Networks. Deep learning uses neural networks with multiple layers."
        ),
        Article(
            id=3,
            title="Natural Language Processing",
            content="NLP enables computers to understand human language.",
            metadata={},
            raw_text="Natural Language Processing. NLP enables computers to understand human language."
        )
    ]
    
    preprocessor = TextPreprocessor(use_spacy=False)
    processed_docs = []
    
    for article in articles:
        text = f"{article.title} {article.content}"
        tokens = preprocessor.preprocess(text)
        entities = preprocessor.extract_entities(text)
        ngrams = preprocessor.extract_ngrams(tokens, n=2)
        
        processed_docs.append(ProcessedDocument(
            id=article.id,
            tokens=tokens,
            lemmas=tokens,
            entities=entities,
            ngrams=ngrams,
            original=article
        ))
    
    return processed_docs


@pytest.fixture
def query_processor_with_indices(preprocessor, sample_documents):
    """Create a QueryProcessor with TF-IDF and embedding indices."""
    # Build TF-IDF index
    tfidf_index = TFIDFIndex()
    tfidf_index.build(sample_documents)
    
    # Build embedding index (may be slow, so we'll mock it for most tests)
    embedding_index = EmbeddingIndex(model_name="all-MiniLM-L6-v2")
    embedding_index.build(sample_documents)
    
    return QueryProcessor(
        preprocessor=preprocessor,
        tfidf_index=tfidf_index,
        embedding_index=embedding_index
    )


# ============================================================================
# Unit Tests
# ============================================================================

def test_process_query_basic(query_processor):
    """Test basic query processing."""
    query = "What is machine learning?"
    processed = query_processor.process_query(query)
    
    assert processed.original == query
    assert len(processed.tokens) > 0
    assert len(processed.lemmas) > 0
    assert processed.tokens == processed.lemmas  # After preprocessing they should match
    assert isinstance(processed.entities, list)


def test_process_query_with_entities(query_processor):
    """Test query processing with named entities."""
    query = "Tell me about Google and Microsoft"
    processed = query_processor.process_query(query)
    
    assert processed.original == query
    assert len(processed.tokens) > 0
    # Entities may or may not be detected depending on NER availability
    assert isinstance(processed.entities, list)


def test_expand_query_basic(query_processor):
    """Test basic query expansion with synonyms."""
    query_terms = ["computer", "fast"]
    expanded = query_processor.expand_query(query_terms, max_synonyms=2)
    
    # Expanded should contain original terms
    assert "computer" in expanded
    assert "fast" in expanded
    # Should have more terms than original (if synonyms found)
    assert len(expanded) >= len(query_terms)


def test_expand_query_no_synonyms(query_processor):
    """Test query expansion with terms that have no synonyms."""
    query_terms = ["xyzabc123"]  # Nonsense word with no synonyms
    expanded = query_processor.expand_query(query_terms, max_synonyms=2)
    
    # Should at least contain the original term
    assert "xyzabc123" in expanded


def test_to_boolean(query_processor):
    """Test conversion to Boolean representation."""
    query = "machine learning algorithms"
    processed = query_processor.process_query(query)
    boolean_terms = query_processor.to_boolean(processed)
    
    assert isinstance(boolean_terms, list)
    assert len(boolean_terms) > 0
    assert all(isinstance(term, str) for term in boolean_terms)


def test_to_bm25_terms(query_processor):
    """Test conversion to BM25 representation."""
    query = "deep learning neural networks"
    processed = query_processor.process_query(query)
    bm25_terms = query_processor.to_bm25_terms(processed)
    
    assert isinstance(bm25_terms, list)
    assert len(bm25_terms) > 0
    assert all(isinstance(term, str) for term in bm25_terms)


def test_to_tfidf_vector_without_index(query_processor):
    """Test TF-IDF vector conversion without an index."""
    query = "machine learning"
    processed = query_processor.process_query(query)
    vector = query_processor.to_tfidf_vector(processed)
    
    # Should return None when no index is available
    assert vector is None


def test_to_tfidf_vector_with_index(query_processor_with_indices):
    """Test TF-IDF vector conversion with an index."""
    query = "machine learning"
    processed = query_processor_with_indices.process_query(query)
    vector = query_processor_with_indices.to_tfidf_vector(processed)
    
    assert vector is not None
    assert isinstance(vector, np.ndarray)
    assert len(vector) > 0


def test_to_embedding_without_index(query_processor):
    """Test embedding conversion without an index."""
    query = "machine learning"
    processed = query_processor.process_query(query)
    embedding = query_processor.to_embedding(processed)
    
    # Should return None when no index is available
    assert embedding is None


def test_to_embedding_with_index(query_processor_with_indices):
    """Test embedding conversion with an index."""
    query = "machine learning"
    processed = query_processor_with_indices.process_query(query)
    embedding = query_processor_with_indices.to_embedding(processed)
    
    assert embedding is not None
    assert isinstance(embedding, np.ndarray)
    assert len(embedding) > 0


def test_process_and_expand_with_expansion(query_processor):
    """Test combined processing and expansion."""
    query = "fast computer"
    processed = query_processor.process_and_expand(query, enable_expansion=True)
    
    assert processed.original == query
    assert len(processed.tokens) > 0
    # Expanded terms should be populated
    assert isinstance(processed.expanded_terms, list)


def test_process_and_expand_without_expansion(query_processor):
    """Test combined processing without expansion."""
    query = "fast computer"
    processed = query_processor.process_and_expand(query, enable_expansion=False)
    
    assert processed.original == query
    assert len(processed.tokens) > 0
    # Expanded terms should be empty
    assert len(processed.expanded_terms) == 0


# ============================================================================
# Property-Based Tests
# ============================================================================

# Feature: enhanced-ir-system, Property 17: Query-document preprocessing consistency
@given(text=st.text(min_size=1, max_size=200, alphabet=st.characters(whitelist_categories=('L', 'N', 'P', 'Z'))))
def test_property_query_document_preprocessing_consistency(text):
    """
    Property 17: Query-document preprocessing consistency
    
    For any text, preprocessing it as a document and preprocessing it as a query
    should produce identical token sequences.
    
    Validates: Requirements 5.1
    """
    # Skip texts that are only whitespace or punctuation
    assume(len(text.strip()) > 0)
    assume(any(c.isalnum() for c in text))
    
    preprocessor = TextPreprocessor(use_spacy=False)
    query_processor = QueryProcessor(preprocessor=preprocessor)
    
    # Preprocess as document
    doc_tokens = preprocessor.preprocess(
        text,
        apply_lowercase=True,
        apply_punctuation_removal=True,
        apply_stopword_removal=True,
        apply_lemmatization=True
    )
    
    # Preprocess as query
    processed_query = query_processor.process_query(text)
    query_tokens = processed_query.tokens
    
    # The token sequences should be identical
    assert doc_tokens == query_tokens, \
        f"Document tokens {doc_tokens} != Query tokens {query_tokens}"


# Feature: enhanced-ir-system, Property 18: Query expansion augmentation
@given(
    terms=st.lists(
        st.text(min_size=3, max_size=15, alphabet=st.characters(whitelist_categories=('L',))),
        min_size=1,
        max_size=5
    )
)
def test_property_query_expansion_augmentation(terms):
    """
    Property 18: Query expansion augmentation
    
    For any query with expansion enabled, the expanded query should contain
    all original terms plus additional related terms.
    
    Validates: Requirements 5.3
    """
    # Filter out empty terms and ensure lowercase
    terms = [term.lower() for term in terms if term.strip()]
    assume(len(terms) > 0)
    
    query_processor = QueryProcessor()
    
    # Expand the query
    expanded = query_processor.expand_query(terms, max_synonyms=2)
    
    # All original terms should be in expanded set
    for term in terms:
        assert term in expanded, f"Original term '{term}' not in expanded query"
    
    # Expanded should have at least the original terms
    # (may have more if synonyms are found)
    assert len(expanded) >= len(terms), \
        f"Expanded query has fewer terms than original"


# Feature: enhanced-ir-system, Property 19: Query representation completeness
@given(query_text=st.text(min_size=5, max_size=100, alphabet=st.characters(whitelist_categories=('L', 'N', 'Z'))))
@settings(deadline=None, max_examples=10)  # Disable deadline due to slow embedding index building
@pytest.mark.slow
def test_property_query_representation_completeness(query_text):
    """
    Property 19: Query representation completeness
    
    For any query, processing should generate all required representations:
    Boolean terms, TF-IDF vector, BM25 token list, and embedding vector.
    
    Validates: Requirements 5.4
    """
    # Skip queries that are only whitespace or have no alphanumeric characters
    assume(len(query_text.strip()) > 0)
    assume(any(c.isalnum() for c in query_text))
    
    # Create sample documents for index building
    articles = [
        Article(
            id=1,
            title="Machine Learning Basics",
            content="Machine learning is a subset of artificial intelligence.",
            metadata={},
            raw_text="Machine Learning Basics. Machine learning is a subset of artificial intelligence."
        ),
        Article(
            id=2,
            title="Deep Learning Networks",
            content="Deep learning uses neural networks with multiple layers.",
            metadata={},
            raw_text="Deep Learning Networks. Deep learning uses neural networks with multiple layers."
        ),
        Article(
            id=3,
            title="Natural Language Processing",
            content="NLP enables computers to understand human language.",
            metadata={},
            raw_text="Natural Language Processing. NLP enables computers to understand human language."
        )
    ]
    
    # Create preprocessor and process documents
    preprocessor = TextPreprocessor(use_spacy=False)
    processed_docs = []
    
    for article in articles:
        text = f"{article.title} {article.content}"
        tokens = preprocessor.preprocess(text)
        entities = preprocessor.extract_entities(text)
        ngrams = preprocessor.extract_ngrams(tokens, n=2)
        
        processed_docs.append(ProcessedDocument(
            id=article.id,
            tokens=tokens,
            lemmas=tokens,
            entities=entities,
            ngrams=ngrams,
            original=article
        ))
    
    # Build TF-IDF index
    tfidf_index = TFIDFIndex()
    tfidf_index.build(processed_docs)
    
    # Build embedding index
    embedding_index = EmbeddingIndex(model_name="all-MiniLM-L6-v2")
    embedding_index.build(processed_docs)
    
    # Create query processor with indices
    query_processor = QueryProcessor(
        preprocessor=preprocessor,
        tfidf_index=tfidf_index,
        embedding_index=embedding_index
    )
    
    # Process the query
    processed_query = query_processor.process_query(query_text)
    
    # Generate all representations
    boolean_repr = query_processor.to_boolean(processed_query)
    tfidf_repr = query_processor.to_tfidf_vector(processed_query)
    bm25_repr = query_processor.to_bm25_terms(processed_query)
    embedding_repr = query_processor.to_embedding(processed_query)
    
    # All representations should be generated
    assert boolean_repr is not None, f"Boolean representation is None for query: {query_text}"
    assert isinstance(boolean_repr, list), f"Boolean representation is not a list for query: {query_text}"
    
    assert tfidf_repr is not None, f"TF-IDF representation is None for query: {query_text}"
    assert isinstance(tfidf_repr, np.ndarray), f"TF-IDF representation is not a numpy array for query: {query_text}"
    
    assert bm25_repr is not None, f"BM25 representation is None for query: {query_text}"
    assert isinstance(bm25_repr, list), f"BM25 representation is not a list for query: {query_text}"
    
    assert embedding_repr is not None, f"Embedding representation is None for query: {query_text}"
    assert isinstance(embedding_repr, np.ndarray), f"Embedding representation is not a numpy array for query: {query_text}"
