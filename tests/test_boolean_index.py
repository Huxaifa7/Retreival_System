"""
Property-based tests for Boolean index.

Tests verify that the inverted index correctly maps terms to documents
and that Boolean operators work as expected.
"""

from hypothesis import given, strategies as st, settings, assume, HealthCheck
from hypothesis.strategies import composite
from src.models import Article, ProcessedDocument, Entity
from src.boolean_index import BooleanIndex


# Custom Hypothesis strategies for generating test data
@composite
def processed_document_strategy(draw):
    """Generate a ProcessedDocument with random tokens and lemmas."""
    doc_id = draw(st.integers(min_value=0, max_value=10000))
    
    # Generate tokens and lemmas (use simple lowercase words from a fixed set)
    # This is much faster than generating random text
    word_pool = ['apple', 'banana', 'cat', 'dog', 'elephant', 'fish', 'grape', 
                 'house', 'ice', 'jump', 'kite', 'lion', 'moon', 'nest', 'orange']
    
    num_tokens = draw(st.integers(min_value=1, max_value=10))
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
def document_list_strategy(draw):
    """Generate a list of ProcessedDocuments with unique IDs."""
    num_docs = draw(st.integers(min_value=1, max_value=5))
    docs = []
    used_ids = set()
    
    for i in range(num_docs):
        doc = draw(processed_document_strategy())
        # Ensure unique IDs by using sequential IDs
        doc.id = i
        docs.append(doc)
    
    return docs


# Feature: enhanced-ir-system, Property 12: Inverted index correctness
# Validates: Requirements 4.1
@settings(suppress_health_check=[HealthCheck.too_slow])
@given(documents=document_list_strategy())
def test_inverted_index_correctness(documents):
    """
    Property 12: Inverted index correctness
    
    For any term appearing in a document, the Boolean inverted index should
    map that term to a list containing the document's ID.
    """
    # Build the index
    index = BooleanIndex()
    index.build(documents)
    
    # Verify that every term in every document is in the index
    for doc in documents:
        # Check lemmas
        for term in doc.lemmas:
            assert term in index.index, \
                f"Term '{term}' from document {doc.id} not found in index"
            assert doc.id in index.index[term], \
                f"Document {doc.id} not in posting list for term '{term}'"
        
        # Check n-grams
        for ngram in doc.ngrams:
            assert ngram in index.index, \
                f"N-gram '{ngram}' from document {doc.id} not found in index"
            assert doc.id in index.index[ngram], \
                f"Document {doc.id} not in posting list for n-gram '{ngram}'"
    
    # Verify that the index doesn't contain documents that don't have the term
    for term, doc_ids in index.index.items():
        for doc_id in doc_ids:
            # Find the document
            doc = next((d for d in documents if d.id == doc_id), None)
            assert doc is not None, f"Document {doc_id} in index but not in document list"
            
            # Verify the term appears in the document's lemmas or ngrams
            assert term in doc.lemmas or term in doc.ngrams, \
                f"Term '{term}' in index for document {doc_id} but not in document's lemmas or ngrams"


# Feature: enhanced-ir-system, Property 20: Boolean AND correctness
# Validates: Requirements 6.1
@settings(suppress_health_check=[HealthCheck.too_slow])
@given(documents=document_list_strategy(), query_terms=st.lists(st.sampled_from(['apple', 'banana', 'cat', 'dog', 'elephant']), min_size=1, max_size=3))
def test_boolean_and_correctness(documents, query_terms):
    """
    Property 20: Boolean AND correctness
    
    For any Boolean query with AND operator, all returned documents should
    contain all query terms.
    """
    # Build the index
    index = BooleanIndex()
    index.build(documents)
    
    # Search with AND operator
    results = index.search(query_terms, operator="AND")
    
    # Verify that all returned documents contain all query terms
    for doc_id in results:
        # Find the document
        doc = next((d for d in documents if d.id == doc_id), None)
        assert doc is not None, f"Document {doc_id} in results but not in document list"
        
        # Verify all query terms appear in the document
        for term in query_terms:
            assert term in doc.lemmas or term in doc.ngrams, \
                f"Document {doc_id} returned for AND query but doesn't contain term '{term}'"
    
    # Verify that no documents were missed (all documents containing all terms are returned)
    for doc in documents:
        all_terms_present = all(term in doc.lemmas or term in doc.ngrams for term in query_terms)
        if all_terms_present:
            assert doc.id in results, \
                f"Document {doc.id} contains all query terms but was not returned"


# Feature: enhanced-ir-system, Property 21: Boolean OR correctness
# Validates: Requirements 6.1
@settings(suppress_health_check=[HealthCheck.too_slow])
@given(documents=document_list_strategy(), query_terms=st.lists(st.sampled_from(['apple', 'banana', 'cat', 'dog', 'elephant']), min_size=1, max_size=3))
def test_boolean_or_correctness(documents, query_terms):
    """
    Property 21: Boolean OR correctness
    
    For any Boolean query with OR operator, all returned documents should
    contain at least one query term.
    """
    # Build the index
    index = BooleanIndex()
    index.build(documents)
    
    # Search with OR operator
    results = index.search(query_terms, operator="OR")
    
    # Verify that all returned documents contain at least one query term
    for doc_id in results:
        # Find the document
        doc = next((d for d in documents if d.id == doc_id), None)
        assert doc is not None, f"Document {doc_id} in results but not in document list"
        
        # Verify at least one query term appears in the document
        has_any_term = any(term in doc.lemmas or term in doc.ngrams for term in query_terms)
        assert has_any_term, \
            f"Document {doc_id} returned for OR query but doesn't contain any query terms"
    
    # Verify that no documents were missed (all documents containing any term are returned)
    for doc in documents:
        has_any_term = any(term in doc.lemmas or term in doc.ngrams for term in query_terms)
        if has_any_term:
            assert doc.id in results, \
                f"Document {doc.id} contains at least one query term but was not returned"


# Feature: enhanced-ir-system, Property 22: Boolean NOT correctness
# Validates: Requirements 6.1
@settings(suppress_health_check=[HealthCheck.too_slow])
@given(documents=document_list_strategy(), query_term=st.sampled_from(['apple', 'banana', 'cat', 'dog', 'elephant']))
def test_boolean_not_correctness(documents, query_term):
    """
    Property 22: Boolean NOT correctness
    
    For any Boolean query with NOT operator, no returned documents should
    contain the negated term.
    """
    # Build the index
    index = BooleanIndex()
    index.build(documents)
    
    # Search with NOT operator (pass as single-element list)
    results = index.search([query_term], operator="NOT")
    
    # Verify that no returned documents contain the negated term
    for doc_id in results:
        # Find the document
        doc = next((d for d in documents if d.id == doc_id), None)
        assert doc is not None, f"Document {doc_id} in results but not in document list"
        
        # Verify the negated term does NOT appear in the document
        assert query_term not in doc.lemmas and query_term not in doc.ngrams, \
            f"Document {doc_id} returned for NOT query but contains the negated term '{query_term}'"
    
    # Verify that no documents were missed (all documents NOT containing the term are returned)
    for doc in documents:
        term_not_present = query_term not in doc.lemmas and query_term not in doc.ngrams
        if term_not_present:
            assert doc.id in results, \
                f"Document {doc.id} doesn't contain term '{query_term}' but was not returned by NOT query"
