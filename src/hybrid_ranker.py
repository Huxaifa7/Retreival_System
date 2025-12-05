"""
Hybrid ranking module for the Enhanced IR System.

This module combines multiple retrieval scores (BM25, TF-IDF, embeddings)
using weighted aggregation to produce improved ranking results.
"""

from typing import Dict, List, Tuple
import numpy as np


class HybridRanker:
    """
    Combines multiple retrieval scores using weighted aggregation.
    
    The hybrid ranker normalizes scores from different retrieval strategies
    to a common scale [0, 1] and combines them using configurable weights:
    
        final_score = alpha * BM25 + beta * TF-IDF + gamma * Embedding
    
    where alpha + beta + gamma = 1.0 (recommended but not enforced).
    """
    
    def __init__(self, alpha: float = 0.4, beta: float = 0.3, gamma: float = 0.3):
        """
        Initialize the hybrid ranker with weight parameters.
        
        Args:
            alpha: Weight for BM25 scores (default: 0.4)
            beta: Weight for TF-IDF scores (default: 0.3)
            gamma: Weight for embedding scores (default: 0.3)
        """
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
    
    def normalize_scores(self, scores: List[float]) -> List[float]:
        """
        Normalize scores to the range [0, 1] using min-max normalization.
        
        Applies the transformation:
            normalized = (score - min) / (max - min)
        
        If all scores are identical (max == min), returns all 1.0 values.
        If the list is empty, returns an empty list.
        
        Args:
            scores: List of raw scores from a retrieval strategy
            
        Returns:
            List of normalized scores in range [0, 1]
        """
        if not scores:
            return []
        
        # Convert to numpy array for efficient computation
        scores_array = np.array(scores)
        
        min_score = scores_array.min()
        max_score = scores_array.max()
        
        # Handle case where all scores are identical
        if max_score == min_score:
            # All scores are the same, return all 1.0
            return [1.0] * len(scores)
        
        # Min-max normalization
        normalized = (scores_array - min_score) / (max_score - min_score)
        
        return normalized.tolist()
    
    def combine_scores(
        self,
        bm25_scores: Dict[int, float],
        tfidf_scores: Dict[int, float],
        embedding_scores: Dict[int, float]
    ) -> Dict[int, float]:
        """
        Combine normalized scores from multiple retrieval strategies.
        
        For each document that appears in any of the score dictionaries,
        computes a weighted combination:
        
            final_score = alpha * BM25 + beta * TF-IDF + gamma * Embedding
        
        Documents missing from a particular strategy receive a score of 0.0
        for that strategy.
        
        Args:
            bm25_scores: Dictionary mapping doc_id to normalized BM25 score
            tfidf_scores: Dictionary mapping doc_id to normalized TF-IDF score
            embedding_scores: Dictionary mapping doc_id to normalized embedding score
            
        Returns:
            Dictionary mapping doc_id to combined final score
        """
        # Get all unique document IDs from all strategies
        all_doc_ids = set(bm25_scores.keys()) | set(tfidf_scores.keys()) | set(embedding_scores.keys())
        
        combined = {}
        
        for doc_id in all_doc_ids:
            # Get score from each strategy, defaulting to 0.0 if not present
            bm25_score = bm25_scores.get(doc_id, 0.0)
            tfidf_score = tfidf_scores.get(doc_id, 0.0)
            embedding_score = embedding_scores.get(doc_id, 0.0)
            
            # Compute weighted combination
            final_score = (
                self.alpha * bm25_score +
                self.beta * tfidf_score +
                self.gamma * embedding_score
            )
            
            combined[doc_id] = final_score
        
        return combined
    
    def rank(self, combined_scores: Dict[int, float], k: int = 10) -> List[Tuple[int, float]]:
        """
        Sort documents by combined score and return top-k results.
        
        Args:
            combined_scores: Dictionary mapping doc_id to combined score
            k: Number of top results to return (default: 10)
            
        Returns:
            List of (doc_id, score) tuples sorted by score in descending order.
            Returns at most k results, or fewer if fewer documents are available.
        """
        # Sort by score in descending order
        sorted_results = sorted(
            combined_scores.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        # Return top-k results
        return sorted_results[:k]
    
    def hybrid_search(
        self,
        bm25_results: List[Tuple[int, float]],
        tfidf_results: List[Tuple[int, float]],
        embedding_results: List[Tuple[int, float]],
        k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Convenience method to perform complete hybrid ranking pipeline.
        
        This method:
        1. Extracts scores from each result list
        2. Normalizes scores for each strategy
        3. Combines normalized scores using weights
        4. Ranks documents by combined score
        
        Args:
            bm25_results: List of (doc_id, score) from BM25 search
            tfidf_results: List of (doc_id, score) from TF-IDF search
            embedding_results: List of (doc_id, score) from embedding search
            k: Number of top results to return (default: 10)
            
        Returns:
            List of (doc_id, score) tuples sorted by combined score descending
        """
        # Convert result lists to dictionaries
        bm25_dict = {doc_id: score for doc_id, score in bm25_results}
        tfidf_dict = {doc_id: score for doc_id, score in tfidf_results}
        embedding_dict = {doc_id: score for doc_id, score in embedding_results}
        
        # Normalize scores for each strategy
        if bm25_dict:
            bm25_scores_list = list(bm25_dict.values())
            normalized_bm25_list = self.normalize_scores(bm25_scores_list)
            bm25_normalized = dict(zip(bm25_dict.keys(), normalized_bm25_list))
        else:
            bm25_normalized = {}
        
        if tfidf_dict:
            tfidf_scores_list = list(tfidf_dict.values())
            normalized_tfidf_list = self.normalize_scores(tfidf_scores_list)
            tfidf_normalized = dict(zip(tfidf_dict.keys(), normalized_tfidf_list))
        else:
            tfidf_normalized = {}
        
        if embedding_dict:
            embedding_scores_list = list(embedding_dict.values())
            normalized_embedding_list = self.normalize_scores(embedding_scores_list)
            embedding_normalized = dict(zip(embedding_dict.keys(), normalized_embedding_list))
        else:
            embedding_normalized = {}
        
        # Combine normalized scores
        combined = self.combine_scores(bm25_normalized, tfidf_normalized, embedding_normalized)
        
        # Rank and return top-k
        return self.rank(combined, k=k)
