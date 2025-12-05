"""
Property-based tests for BM25 index.

Tests verify that the BM25 index correctly stores term frequencies
and document lengths for all documents in the corpus.
"""

from hypothesis import given, strategies as st, settings, assume, HealthCheck
from hypothesis.strategies import composite
from src.models import Article, ProcessedDocument, Entity
from src.bm25_index import BM25Index


# Custom Hypothesis strategies for generating test data
@composite
def processed_document_strategy(draw, doc_id=None):
    """Generate a ProcessedDocument with random tokens and lemmas."""
    if doc_id is None:
        doc_id = draw(st.integers(min_value=0, max_value=10000))
    
    # Generate tokens and lemmas (use simple lowercase words from a fixed set)
    word_pool = ['apple', 'banana', 'cat', 'dog', 'elephant', 'fish', 'grape', 
                 'house', 'ice', 'jump', 'kite', 'lion', 'moon', 'nest', 'orange',
                 'python', 'query', 'robot', 'search', 'tree', 'umbrella', 'vector',
                 'water', 'xray', 'yellow', 'zebra']
    
    num_tokens = draw(st.integers(min_value=3, max_value=15))
    tokens = draw(st.lists(st.sampled_from(word_pool), min_size=num_tokens, max_size=num_tokens))
    
    # Lemmas are the same as tokens for simplicity
    lemmas = tokens.copy()
    
    # Generate some n-grams
    ngrams = []
    if len(tokens) >= 2:
        num_ngrams = draw(st.integers(min_value=0, max_value=min(3, len(tokens) - 1)))
        for _ in range(num_ngrams):
            start = draw(st.integers(min_value=0, max_value=len(tokens) - 2))
            ngram = f"{tokens[start]} {tokens[start + 1]}"
            ngrams.append(ngram)
    
    # Create a simple article
    article = Article(
        id=doc_id,
        title=f"Document {doc_id}",
        content=" ".join(tokens),
        metadata={},
        raw_text=" ".join(tokens)
    )
    
    return ProcessedDocument(
        id=doc_id,
        tokens=tokens,
        lemmas=lemmas,
        entities=[],
        ngrams=ngrams,
        original=article
    )


@composite
def document_list_strategy(draw, min_docs=2, max_docs=5):
    """Generate a list of ProcessedDocuments with unique IDs."""
    num_docs = draw(st.integers(min_value=min_docs, max_value=max_docs))
    docs = []
    
    for i in range(num_docs):
        doc = draw(processed_document_strategy(doc_id=i))
        docs.append(doc)
    
    return docs


# Feature: enhanced-ir-system, Property 14: BM25 index completeness
# Validates: Requirements 4.3
@settings(suppress_health_check=[HealthCheck.too_slow], max_examples=100)
@given(documents=document_list_strategy())
def test_bm25_index_completeness(documents):
    """
    Property 14: BM25 index completeness
    
    For any document in the corpus, the BM25 index should store term
    frequencies and document length for that document.
    """
    # Build the index
    index = BM25Index()
    index.build(documents)
    
    # Verify that every document has term frequencies and document length stored
    for doc in documents:
        # Check that document length is stored
        doc_length = index.get_document_length(doc.id)
        expected_length = len(doc.lemmas) + len(doc.ngrams)
        
        assert doc_length == expected_length, \
            f"Document {doc.id} length mismatch: expected {expected_length}, got {doc_length}"
        
        # Check that term frequencies are stored for this document
        assert doc.id in index.term_frequencies, \
            f"Document {doc.id} not found in term_frequencies"
        
        # Verify term frequencies match the actual token counts
        # Note: n-grams are stored with underscores instead of spaces
        ngrams_as_tokens = [ngram.replace(' ', '_') for ngram in doc.ngrams]
        all_tokens = doc.lemmas + ngrams_as_tokens
        expected_freq = {}
        for term in all_tokens:
            expected_freq[term] = expected_freq.get(term, 0) + 1
        
        # Check each term's frequency
        for term, expected_count in expected_freq.items():
            actual_count = index.get_term_frequency(doc.id, term)
            assert actual_count == expected_count, \
                f"Term '{term}' in document {doc.id}: expected freq {expected_count}, got {actual_count}"
        
        # Verify no extra terms are stored
        stored_terms = set(index.term_frequencies[doc.id].keys())
        expected_terms = set(expected_freq.keys())
        assert stored_terms == expected_terms, \
            f"Document {doc.id} has unexpected terms: {stored_terms - expected_terms}"
