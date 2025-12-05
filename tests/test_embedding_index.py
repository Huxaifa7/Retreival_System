"""
Property-based tests for Embedding index.

Tests verify that embeddings are correctly stored and retrievable
from the FAISS index for all documents.
"""

import numpy as np
from hypothesis import given, strategies as st, settings, HealthCheck
from hypothesis.strategies import composite
from src.models import Article, ProcessedDocument, Entity
from src.embedding_index import EmbeddingIndex


# Custom Hypothesis strategies for generating test data
@composite
def processed_document_strategy(draw, doc_id=None):
    """Generate a ProcessedDocument with random tokens and content."""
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
    
    # Create content from tokens
    content = " ".join(tokens)
    
    # Create a simple article
    article = Article(
        id=doc_id,
        title=f"Document {doc_id}",
        content=content,
        metadata={},
        raw_text=content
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


# Feature: enhanced-ir-system, Property 15: Embedding retrievability
# Validates: Requirements 4.4
@settings(
    suppress_health_check=[HealthCheck.too_slow],
    max_examples=100,
    deadline=None  # Disable deadline due to model loading time
)
@given(documents=document_list_strategy())
def test_embedding_retrievability(documents):
    """
    Property 15: Embedding retrievability
    
    For any document with generated embeddings, the embedding should be
    retrievable from the FAISS index using the document ID.
    """
    # Build the index
    index = EmbeddingIndex()
    index.build(documents)
    
    # Verify that every document has a retrievable embedding
    for doc in documents:
        # Get the embedding for this document
        embedding = index.get_embedding(doc.id)
        
        # Embedding should not be None
        assert embedding is not None, \
            f"Document {doc.id} embedding is None"
        
        # Embedding should be a numpy array
        assert isinstance(embedding, np.ndarray), \
            f"Document {doc.id} embedding is not a numpy array"
        
        # Embedding should have the correct dimension
        assert embedding.shape[0] == index.embedding_dim, \
            f"Document {doc.id} embedding dimension mismatch: expected {index.embedding_dim}, got {embedding.shape[0]}"
        
        # Embedding should be normalized (L2 norm close to 1)
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 0.01, \
            f"Document {doc.id} embedding not normalized: norm = {norm}"
        
        # Document should be in the doc_id_to_idx mapping
        assert doc.id in index.doc_id_to_idx, \
            f"Document {doc.id} not found in doc_id_to_idx mapping"


# Additional test: Verify search returns valid results
@settings(
    suppress_health_check=[HealthCheck.too_slow],
    max_examples=50,
    deadline=None
)
@given(documents=document_list_strategy(min_docs=3, max_docs=5))
def test_embedding_search_returns_indexed_documents(documents):
    """
    Verify that search results only contain documents that were indexed.
    """
    # Build the index
    index = EmbeddingIndex()
    index.build(documents)
    
    # Use the first document's content as a query
    query_text = documents[0].original.content
    
    # Search for similar documents
    results = index.search_by_text(query_text, k=len(documents))
    
    # All returned doc_ids should be from the indexed documents
    indexed_doc_ids = set(doc.id for doc in documents)
    for doc_id, score in results:
        assert doc_id in indexed_doc_ids, \
            f"Search returned doc_id {doc_id} which was not indexed"
        
        # Scores should be between -1 and 1 (cosine similarity)
        assert -1.0 <= score <= 1.0, \
            f"Score {score} is outside valid range [-1, 1]"
