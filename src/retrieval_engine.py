"""
Retrieval engine module for the Enhanced IR System.

This module provides a unified interface for executing different retrieval
strategies including Boolean, TF-IDF, BM25, and embedding-based search.
"""

from typing import List, Tuple, Optional
from src.boolean_index import BooleanIndex
from src.tfidf_index import TFIDFIndex
from src.bm25_index import BM25Index
from src.embedding_index import EmbeddingIndex


class RetrievalEngine:
    """
    Unified retrieval engine supporting multiple search strategies.
    
    Provides a consistent interface for Boolean, TF-IDF, BM25, and
    embedding-based retrieval methods. All methods return ranked results
    as lists of (doc_id, score) tuples.
    """
    
    def __init__(
        self,
        boolean_index: Optional[BooleanIndex] = None,
        tfidf_index: Optional[TFIDFIndex] = None,
        bm25_index: Optional[BM25Index] = None,
        embedding_index: Optional[EmbeddingIndex] = None
    ):
        """
        Initialize the retrieval engine with index instances.
        
        Args:
            boolean_index: BooleanIndex instance for Boolean retrieval
            tfidf_index: TFIDFIndex instance for TF-IDF retrieval
            bm25_index: BM25Index instance for BM25 retrieval
            embedding_index: EmbeddingIndex instance for embedding-based retrieval
        """
        self.boolean_index = boolean_index
        self.tfidf_index = tfidf_index
        self.bm25_index = bm25_index
        self.embedding_index = embedding_index
    
    def boolean_search(
        self,
        query_terms: List[str],
        operator: str = "AND"
    ) -> List[Tuple[int, float]]:
        """
        Execute Boolean retrieval using logical operators.
        
        Returns documents matching the Boolean query. Since Boolean search
        doesn't produce relevance scores, all matching documents receive
        a score of 1.0.
        
        Args:
            query_terms: List of preprocessed query terms (lemmas)
            operator: Boolean operator - "AND", "OR", or "NOT"
            
        Returns:
            List of (doc_id, score) tuples. Score is 1.0 for all matches.
            Results are not ranked (order is arbitrary).
            
        Raises:
            ValueError: If boolean_index is not initialized
        """
        if self.boolean_index is None:
            raise ValueError("Boolean index not initialized")
        
        # Get matching document IDs
        matching_docs = self.boolean_index.search(query_terms, operator)
        
        # Convert to (doc_id, score) tuples with score 1.0
        # Boolean search doesn't rank, so all matches get the same score
        results = [(doc_id, 1.0) for doc_id in matching_docs]
        
        return results
    
    def tfidf_search(
        self,
        query_terms: List[str],
        k: int = 10,
        use_boosted: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Execute TF-IDF retrieval with cosine similarity ranking.
        
        Computes cosine similarity between the query TF-IDF vector and
        all document vectors, returning the top-k most similar documents
        ranked by similarity score.
        
        Args:
            query_terms: List of preprocessed query terms (lemmas and n-grams)
            k: Number of top results to return (default: 10)
            use_boosted: If True, use entity-boosted document vectors (default: True)
            
        Returns:
            List of (doc_id, score) tuples sorted by score descending.
            Scores are cosine similarity values in range [0, 1].
            
        Raises:
            ValueError: If tfidf_index is not initialized
        """
        if self.tfidf_index is None:
            raise ValueError("TF-IDF index not initialized")
        
        # Use the index's search method which handles ranking
        results = self.tfidf_index.search(query_terms, k=k, use_boosted=use_boosted)
        
        return results
    
    def bm25_search(
        self,
        query_terms: List[str],
        k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Execute BM25 retrieval with probabilistic ranking.
        
        Computes BM25 scores for all documents based on term frequencies
        and document lengths, returning the top-k highest scoring documents
        ranked by BM25 score.
        
        Args:
            query_terms: List of preprocessed query terms (lemmas and n-grams)
            k: Number of top results to return (default: 10)
            
        Returns:
            List of (doc_id, score) tuples sorted by score descending.
            Scores are BM25 relevance scores (unbounded, typically 0-20).
            
        Raises:
            ValueError: If bm25_index is not initialized
        """
        if self.bm25_index is None:
            raise ValueError("BM25 index not initialized")
        
        # Use the index's search method which handles ranking
        results = self.bm25_index.search(query_terms, k=k)
        
        return results
    
    def embedding_search(
        self,
        query_text: str,
        k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Execute embedding-based retrieval with semantic similarity.
        
        Encodes the query text into an embedding vector and performs
        k-nearest neighbor search using FAISS, returning the top-k most
        semantically similar documents ranked by cosine similarity.
        
        Args:
            query_text: Query string (can be original text, not necessarily preprocessed)
            k: Number of top results to return (default: 10)
            
        Returns:
            List of (doc_id, score) tuples sorted by score descending.
            Scores are cosine similarity values in range [0, 1].
            
        Raises:
            ValueError: If embedding_index is not initialized
        """
        if self.embedding_index is None:
            raise ValueError("Embedding index not initialized")
        
        # Use the index's search_by_text method which handles encoding and ranking
        results = self.embedding_index.search_by_text(query_text, k=k)
        
        return results
