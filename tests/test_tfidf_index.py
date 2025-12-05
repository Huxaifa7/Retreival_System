"""
Property-based tests for TF-IDF index.

Tests verify that the TF-IDF index correctly computes term weights,
applies entity boosting, and maintains proper ranking order.
"""

from hypothesis import given, strategies as st, settings, assume, HealthCheck
from hypothesis.strategies import composite
import numpy as np
from src.models import Article, ProcessedDocument, Entity
from src.tfidf_index import TFIDFIndex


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


@composite
def document_with_rare_term_strategy(draw):
    """
    Generate a document collection where one term appears in fewer documents.
    
    Returns a tuple of (documents, rare_term, common_term) where:
    - rare_term appears in exactly 1 document
    - common_term appears in all documents
    """
    # Use fixed terms for rare and common
    rare_term = 'xray'  # Will appear in only 1 document
    common_term = 'apple'  # Will appear in all documents
    
    # Generate 3-5 documents
    num_docs = draw(st.integers(min_value=3, max_value=5))
    docs = []
    
    for i in range(num_docs):
        # Base word pool without rare term
        word_pool = ['apple', 'banana', 'cat', 'dog', 'elephant', 'fish', 'grape']
        
        num_tokens = draw(st.integers(min_value=3, max_value=8))
        tokens = draw(st.lists(st.sampled_from(word_pool), min_size=num_tokens, max_size=num_tokens))
        
        # Ensure common term is in all documents
        if common_term not in tokens:
            tokens.append(common_term)
        
        # Add rare term only to the first document
        if i == 0:
            tokens.append(rare_term)
        
        lemmas = tokens.copy()
        
        article = Article(
            id=i,
            title=f"Document {i}",
            content=" ".join(tokens),
            metadata={},
            raw_text=" ".join(tokens)
        )
        
        doc = ProcessedDocument(
            id=i,
            tokens=tokens,
            lemmas=lemmas,
            entities=[],
            ngrams=[],
            original=article
        )
        docs.append(doc)
    
    return (docs, rare_term, common_term)


# Feature: enhanced-ir-system, Property 13: TF-IDF rare term weighting
# Validates: Requirements 4.2
@settings(suppress_health_check=[HealthCheck.too_slow], max_examples=100)
@given(data=document_with_rare_term_strategy())
def test_tfidf_rare_term_weighting(data):
    """
    Property 13: TF-IDF rare term weighting
    
    For any two terms where one appears in fewer documents, the rarer term
    should have higher IDF weight.
    """
    docs, rare_term, common_term = data
    
    # Build the index
    index = TFIDFIndex()
    index.build(docs)
    
    # Get IDF weights for both terms
    rare_idf = index.get_idf(rare_term)
    common_idf = index.get_idf(common_term)
    
    # Verify that the rare term has higher IDF weight
    # The rare term appears in 1 document, common term appears in all
    assert rare_idf > common_idf, \
        f"Rare term '{rare_term}' (IDF={rare_idf}) should have higher IDF than " \
        f"common term '{common_term}' (IDF={common_idf})"



@composite
def document_with_entity_strategy(draw):
    """
    Generate a document collection where some documents have entity terms.
    
    Returns a tuple of (documents, entity_term, non_entity_term) where:
    - entity_term is marked as an entity in one document
    - non_entity_term is a regular term with similar frequency
    """
    # Use fixed terms for entity and non-entity
    entity_term = 'microsoft'  # Will be marked as an entity (ORG)
    non_entity_term = 'banana'  # Regular term, not an entity
    
    # Generate 3-5 documents
    num_docs = draw(st.integers(min_value=3, max_value=5))
    docs = []
    
    for i in range(num_docs):
        # Base word pool
        word_pool = ['apple', 'banana', 'cat', 'dog', 'elephant', 'fish', 'grape']
        
        num_tokens = draw(st.integers(min_value=3, max_value=8))
        tokens = draw(st.lists(st.sampled_from(word_pool), min_size=num_tokens, max_size=num_tokens))
        
        # Add both terms to the first document
        if i == 0:
            tokens.append(entity_term)
            tokens.append(non_entity_term)
        
        lemmas = tokens.copy()
        
        # Create entity for the entity_term in the first document
        entities = []
        if i == 0:
            # Find position of entity_term in the content
            content = " ".join(tokens)
            start_pos = content.find(entity_term)
            if start_pos >= 0:
                entities.append(Entity(
                    text=entity_term,
                    label='ORG',
                    start=start_pos,
                    end=start_pos + len(entity_term)
                ))
        
        article = Article(
            id=i,
            title=f"Document {i}",
            content=" ".join(tokens),
            metadata={},
            raw_text=" ".join(tokens)
        )
        
        doc = ProcessedDocument(
            id=i,
            tokens=tokens,
            lemmas=lemmas,
            entities=entities,
            ngrams=[],
            original=article
        )
        docs.append(doc)
    
    return (docs, entity_term, non_entity_term)


# Feature: enhanced-ir-system, Property 10: Entity weight boosting
# Validates: Requirements 3.2
@settings(suppress_health_check=[HealthCheck.too_slow], max_examples=100)
@given(data=document_with_entity_strategy())
def test_entity_weight_boosting(data):
    """
    Property 10: Entity weight boosting
    
    For any document, terms identified as named entities should have higher
    weights in the TF-IDF index than non-entity terms with similar frequency.
    """
    docs, entity_term, non_entity_term = data
    
    # Build the index with entity boosting
    index = TFIDFIndex(entity_boost_factor=2.0)
    index.build(docs)
    
    # Get the document that contains both terms (doc 0)
    doc_id = 0
    
    # Get the boosted vector for the document
    boosted_vector = index.get_vector(doc_id, use_boosted=True)
    
    # Get the non-boosted vector for comparison
    non_boosted_vector = index.get_vector(doc_id, use_boosted=False)
    
    # Skip if vectors are None (shouldn't happen with valid data)
    assume(boosted_vector is not None)
    assume(non_boosted_vector is not None)
    
    # Get the vocabulary to find term indices
    vocabulary = index.vectorizer.vocabulary_
    
    # Skip if terms are not in vocabulary
    assume(entity_term in vocabulary)
    assume(non_entity_term in vocabulary)
    
    entity_idx = vocabulary[entity_term]
    non_entity_idx = vocabulary[non_entity_term]
    
    # Get the weights before and after boosting
    entity_weight_before = non_boosted_vector[entity_idx]
    entity_weight_after = boosted_vector[entity_idx]
    non_entity_weight_before = non_boosted_vector[non_entity_idx]
    non_entity_weight_after = boosted_vector[non_entity_idx]
    
    # The entity term should have been boosted (weight increased relative to non-entity)
    # Since we normalize after boosting, we check the ratio change
    # Before boosting, both terms should have similar weights (both appear once)
    # After boosting, entity term should have higher relative weight
    
    # Calculate the ratio of entity to non-entity weight
    # Before boosting, they should be similar (ratio close to 1)
    # After boosting, entity should be higher (ratio > 1)
    
    # Skip if non-entity weight is zero (to avoid division by zero)
    assume(non_entity_weight_after > 0)
    assume(non_entity_weight_before > 0)
    
    ratio_before = entity_weight_before / non_entity_weight_before
    ratio_after = entity_weight_after / non_entity_weight_after
    
    # The ratio should increase after boosting
    # (entity term gets boosted, so its relative weight increases)
    assert ratio_after > ratio_before, \
        f"Entity term '{entity_term}' should have higher relative weight after boosting. " \
        f"Ratio before: {ratio_before:.4f}, Ratio after: {ratio_after:.4f}"
