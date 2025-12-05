"""
Tests for the HybridRanker module.

This module tests the hybrid ranking functionality including score normalization,
score combination, and ranking order.
"""

import pytest
from hypothesis import given, strategies as st, assume
from src.hybrid_ranker import HybridRanker


class TestHybridRankerBasic:
    """Basic unit tests for HybridRanker functionality."""
    
    def test_initialization_default_weights(self):
        """Test HybridRanker initialization with default weights."""
        ranker = HybridRanker()
        assert ranker.alpha == 0.4
        assert ranker.beta == 0.3
        assert ranker.gamma == 0.3
    
    def test_initialization_custom_weights(self):
        """Test HybridRanker initialization with custom weights."""
        ranker = HybridRanker(alpha=0.5, beta=0.3, gamma=0.2)
        assert ranker.alpha == 0.5
        assert ranker.beta == 0.3
        assert ranker.gamma == 0.2
    
    def test_normalize_scores_empty_list(self):
        """Test normalization with empty list."""
        ranker = HybridRanker()
        result = ranker.normalize_scores([])
        assert result == []
    
    def test_normalize_scores_single_value(self):
        """Test normalization with single value."""
        ranker = HybridRanker()
        result = ranker.normalize_scores([5.0])
        assert result == [1.0]
    
    def test_normalize_scores_identical_values(self):
        """Test normalization when all scores are identical."""
        ranker = HybridRanker()
        result = ranker.normalize_scores([3.0, 3.0, 3.0])
        assert result == [1.0, 1.0, 1.0]
    
    def test_normalize_scores_basic_range(self):
        """Test normalization with basic range."""
        ranker = HybridRanker()
        result = ranker.normalize_scores([0.0, 5.0, 10.0])
        assert result == [0.0, 0.5, 1.0]
    
    def test_combine_scores_basic(self):
        """Test basic score combination."""
        ranker = HybridRanker(alpha=0.5, beta=0.3, gamma=0.2)
        
        bm25_scores = {1: 0.8, 2: 0.6}
        tfidf_scores = {1: 0.7, 3: 0.5}
        embedding_scores = {2: 0.9, 3: 0.4}
        
        combined = ranker.combine_scores(bm25_scores, tfidf_scores, embedding_scores)
        
        # Doc 1: 0.5*0.8 + 0.3*0.7 + 0.2*0.0 = 0.4 + 0.21 + 0.0 = 0.61
        assert abs(combined[1] - 0.61) < 0.001
        
        # Doc 2: 0.5*0.6 + 0.3*0.0 + 0.2*0.9 = 0.3 + 0.0 + 0.18 = 0.48
        assert abs(combined[2] - 0.48) < 0.001
        
        # Doc 3: 0.5*0.0 + 0.3*0.5 + 0.2*0.4 = 0.0 + 0.15 + 0.08 = 0.23
        assert abs(combined[3] - 0.23) < 0.001
    
    def test_rank_basic(self):
        """Test basic ranking functionality."""
        ranker = HybridRanker()
        
        combined_scores = {1: 0.8, 2: 0.9, 3: 0.7, 4: 0.95}
        
        ranked = ranker.rank(combined_scores, k=3)
        
        # Should return top 3 in descending order
        assert len(ranked) == 3
        assert ranked[0] == (4, 0.95)
        assert ranked[1] == (2, 0.9)
        assert ranked[2] == (1, 0.8)
    
    def test_rank_fewer_than_k(self):
        """Test ranking when fewer documents than k."""
        ranker = HybridRanker()
        
        combined_scores = {1: 0.8, 2: 0.9}
        
        ranked = ranker.rank(combined_scores, k=10)
        
        # Should return all 2 documents
        assert len(ranked) == 2
        assert ranked[0] == (2, 0.9)
        assert ranked[1] == (1, 0.8)
    
    def test_hybrid_search_integration(self):
        """Test complete hybrid search pipeline."""
        ranker = HybridRanker(alpha=1.0/3, beta=1.0/3, gamma=1.0/3)
        
        bm25_results = [(1, 10.0), (2, 8.0), (3, 6.0)]
        tfidf_results = [(1, 0.9), (2, 0.7), (4, 0.8)]
        embedding_results = [(2, 0.95), (3, 0.85), (4, 0.75)]
        
        results = ranker.hybrid_search(bm25_results, tfidf_results, embedding_results, k=4)
        
        # Should return all 4 unique documents, ranked by combined score
        assert len(results) == 4
        
        # All results should be tuples of (doc_id, score)
        for doc_id, score in results:
            assert isinstance(doc_id, int)
            assert isinstance(score, float)
            assert 0.0 <= score <= 1.0  # Combined normalized scores


# Property-Based Tests

# Feature: enhanced-ir-system, Property 24: Hybrid score computation
@given(
    alpha=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    beta=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    gamma=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    bm25_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    tfidf_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    embedding_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False)
)
def test_property_hybrid_score_computation(alpha, beta, gamma, bm25_score, tfidf_score, embedding_score):
    """
    Property 24: Hybrid score computation
    
    For any document with BM25, TF-IDF, and embedding scores, the hybrid score
    should equal alpha*BM25 + beta*TF-IDF + gamma*Embedding where alpha, beta, gamma
    are the configured weights.
    
    Validates: Requirements 7.1
    """
    ranker = HybridRanker(alpha=alpha, beta=beta, gamma=gamma)
    
    # Create score dictionaries with a single document
    bm25_scores = {1: bm25_score}
    tfidf_scores = {1: tfidf_score}
    embedding_scores = {1: embedding_score}
    
    # Combine scores
    combined = ranker.combine_scores(bm25_scores, tfidf_scores, embedding_scores)
    
    # Expected score
    expected_score = alpha * bm25_score + beta * tfidf_score + gamma * embedding_score
    
    # Verify the combined score matches the formula
    assert abs(combined[1] - expected_score) < 1e-6, \
        f"Expected {expected_score}, got {combined[1]}"


# Feature: enhanced-ir-system, Property 25: Score normalization bounds
@given(
    scores=st.lists(
        st.floats(min_value=-1000.0, max_value=1000.0, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=100
    )
)
def test_property_score_normalization_bounds(scores):
    """
    Property 25: Score normalization bounds
    
    For any set of scores from a retrieval strategy, after normalization,
    all scores should fall within the range [0, 1].
    
    Validates: Requirements 7.2
    """
    ranker = HybridRanker()
    
    # Normalize scores
    normalized = ranker.normalize_scores(scores)
    
    # Verify all normalized scores are in [0, 1]
    for score in normalized:
        assert 0.0 <= score <= 1.0, \
            f"Normalized score {score} is outside [0, 1] range"
    
    # Verify we have the same number of scores
    assert len(normalized) == len(scores)


# Feature: enhanced-ir-system, Property 26: Hybrid ranking order
@given(
    num_docs=st.integers(min_value=1, max_value=50),
    k=st.integers(min_value=1, max_value=20)
)
def test_property_hybrid_ranking_order(num_docs, k):
    """
    Property 26: Hybrid ranking order
    
    For any set of documents with hybrid scores, the final ranked list
    should be ordered by combined score in descending order.
    
    Validates: Requirements 7.3
    """
    ranker = HybridRanker()
    
    # Generate random combined scores for documents
    combined_scores = {}
    for doc_id in range(num_docs):
        # Generate random score in [0, 1]
        import random
        combined_scores[doc_id] = random.random()
    
    # Rank documents
    ranked = ranker.rank(combined_scores, k=k)
    
    # Verify results are in descending order by score
    for i in range(len(ranked) - 1):
        current_score = ranked[i][1]
        next_score = ranked[i + 1][1]
        assert current_score >= next_score, \
            f"Scores not in descending order: {current_score} < {next_score}"
    
    # Verify we got at most k results
    assert len(ranked) <= k
    
    # Verify we got at most num_docs results
    assert len(ranked) <= num_docs
    
    # Verify all returned doc_ids are valid
    for doc_id, score in ranked:
        assert doc_id in combined_scores
        assert combined_scores[doc_id] == score


# Additional property test for normalization edge cases
@given(
    scores=st.lists(
        st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=50
    )
)
def test_property_normalization_preserves_order(scores):
    """
    Property: Normalization preserves relative order
    
    For any set of scores, normalization should preserve the relative
    ordering of scores (if score_a > score_b before, then normalized_a >= normalized_b).
    """
    # Skip if all scores are identical (order is undefined)
    assume(len(set(scores)) > 1)
    
    ranker = HybridRanker()
    
    # Create pairs of (original_score, index)
    indexed_scores = list(enumerate(scores))
    
    # Normalize
    normalized = ranker.normalize_scores(scores)
    
    # Check that relative order is preserved
    for i in range(len(scores)):
        for j in range(len(scores)):
            if scores[i] > scores[j]:
                assert normalized[i] >= normalized[j], \
                    f"Order not preserved: scores[{i}]={scores[i]} > scores[{j}]={scores[j]}, " \
                    f"but normalized[{i}]={normalized[i]} < normalized[{j}]={normalized[j]}"
            elif scores[i] < scores[j]:
                assert normalized[i] <= normalized[j], \
                    f"Order not preserved: scores[{i}]={scores[i]} < scores[{j}]={scores[j]}, " \
                    f"but normalized[{i}]={normalized[i]} > normalized[{j}]={normalized[j]}"


# Property test for combine_scores with missing documents
@given(
    num_docs=st.integers(min_value=1, max_value=20),
    alpha=st.floats(min_value=0.0, max_value=1.0),
    beta=st.floats(min_value=0.0, max_value=1.0),
    gamma=st.floats(min_value=0.0, max_value=1.0)
)
def test_property_combine_scores_handles_missing_docs(num_docs, alpha, beta, gamma):
    """
    Property: Combine scores handles missing documents correctly
    
    For any document that appears in only some of the score dictionaries,
    the combined score should use 0.0 for missing strategies.
    """
    ranker = HybridRanker(alpha=alpha, beta=beta, gamma=gamma)
    
    import random
    
    # Create score dictionaries with random subsets of documents
    bm25_scores = {}
    tfidf_scores = {}
    embedding_scores = {}
    
    for doc_id in range(num_docs):
        # Randomly include document in each strategy (at least one)
        in_bm25 = random.choice([True, False])
        in_tfidf = random.choice([True, False])
        in_embedding = random.choice([True, False])
        
        # Ensure document appears in at least one strategy
        if not (in_bm25 or in_tfidf or in_embedding):
            in_bm25 = True
        
        if in_bm25:
            bm25_scores[doc_id] = random.random()
        if in_tfidf:
            tfidf_scores[doc_id] = random.random()
        if in_embedding:
            embedding_scores[doc_id] = random.random()
    
    # Combine scores
    combined = ranker.combine_scores(bm25_scores, tfidf_scores, embedding_scores)
    
    # Verify all documents from any strategy appear in combined
    all_doc_ids = set(bm25_scores.keys()) | set(tfidf_scores.keys()) | set(embedding_scores.keys())
    assert set(combined.keys()) == all_doc_ids
    
    # Verify each combined score matches the formula (with 0.0 for missing)
    for doc_id in all_doc_ids:
        bm25_score = bm25_scores.get(doc_id, 0.0)
        tfidf_score = tfidf_scores.get(doc_id, 0.0)
        embedding_score = embedding_scores.get(doc_id, 0.0)
        
        expected = alpha * bm25_score + beta * tfidf_score + gamma * embedding_score
        
        assert abs(combined[doc_id] - expected) < 1e-6, \
            f"Doc {doc_id}: expected {expected}, got {combined[doc_id]}"
