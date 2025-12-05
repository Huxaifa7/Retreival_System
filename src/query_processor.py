"""
Query processing module for the Enhanced IR System.

This module provides query preprocessing, expansion, and transformation
functionality to convert user queries into representations suitable for
different retrieval strategies.
"""

import numpy as np
from typing import List, Optional
from nltk.corpus import wordnet
import nltk
from src.models import ProcessedQuery, Entity
from src.text_preprocessing import TextPreprocessor
from src.tfidf_index import TFIDFIndex
from src.embedding_index import EmbeddingIndex


class QueryProcessor:
    """
    Query processor for transforming user queries into retrieval-ready representations.
    
    Applies the same preprocessing as documents and converts queries into
    representations for Boolean, TF-IDF, BM25, and embedding-based retrieval.
    """
    
    def __init__(self, 
                 preprocessor: Optional[TextPreprocessor] = None,
                 tfidf_index: Optional[TFIDFIndex] = None,
                 embedding_index: Optional[EmbeddingIndex] = None):
        """
        Initialize the query processor.
        
        Args:
            preprocessor: TextPreprocessor instance for query normalization
            tfidf_index: TFIDFIndex instance for TF-IDF vector transformation
            embedding_index: EmbeddingIndex instance for embedding generation
        """
        self.preprocessor = preprocessor if preprocessor else TextPreprocessor()
        self.tfidf_index = tfidf_index
        self.embedding_index = embedding_index
        self._wordnet_initialized = False
    
    def process_query(self, query: str) -> ProcessedQuery:
        """
        Process a query using the same preprocessing as documents.
        
        Applies lowercasing, punctuation removal, tokenization, stopword removal,
        and lemmatization. Also extracts named entities from the query.
        
        Args:
            query: Raw query string
            
        Returns:
            ProcessedQuery object with tokens, lemmas, and entities
        """
        # Apply preprocessing pipeline (same as documents)
        tokens = self.preprocessor.preprocess(
            query,
            apply_lowercase=True,
            apply_punctuation_removal=True,
            apply_stopword_removal=True,
            apply_lemmatization=True
        )
        
        # Get lemmas (same as tokens after preprocessing)
        lemmas = tokens.copy()
        
        # Extract entities from original query (before preprocessing)
        entities = self.preprocessor.extract_entities(query)
        
        # Create ProcessedQuery object
        processed_query = ProcessedQuery(
            original=query,
            tokens=tokens,
            lemmas=lemmas,
            entities=entities,
            expanded_terms=[]
        )
        
        return processed_query
    
    def _ensure_wordnet(self):
        """Ensure WordNet is loaded (lazy initialization)."""
        if not self._wordnet_initialized:
            try:
                # Try to access WordNet
                wordnet.synsets("test")
                self._wordnet_initialized = True
            except LookupError:
                # Download if not available
                try:
                    nltk.download('wordnet', quiet=True)
                    nltk.download('omw-1.4', quiet=True)
                    self._wordnet_initialized = True
                except Exception:
                    # If download fails, mark as initialized anyway to avoid repeated attempts
                    self._wordnet_initialized = True
    
    def expand_query(self, query_terms: List[str], max_synonyms: int = 2) -> List[str]:
        """
        Expand query terms with synonyms using WordNet.
        
        For each query term, adds up to max_synonyms synonyms to improve recall.
        
        Args:
            query_terms: List of preprocessed query terms
            max_synonyms: Maximum number of synonyms to add per term
            
        Returns:
            List of expanded terms (original terms + synonyms)
        """
        # Ensure WordNet is available
        self._ensure_wordnet()
        
        expanded = set(query_terms)  # Start with original terms
        
        try:
            for term in query_terms:
                # Get synsets for the term
                synsets = wordnet.synsets(term)
                
                # Collect synonyms from synsets
                synonyms = set()
                for synset in synsets[:3]:  # Limit to first 3 synsets to avoid noise
                    for lemma in synset.lemmas():
                        synonym = lemma.name().lower().replace('_', ' ')
                        # Only add if different from original term
                        if synonym != term and synonym not in query_terms:
                            synonyms.add(synonym)
                        
                        if len(synonyms) >= max_synonyms:
                            break
                    
                    if len(synonyms) >= max_synonyms:
                        break
                
                # Add synonyms to expanded set
                expanded.update(list(synonyms)[:max_synonyms])
        except Exception:
            # If WordNet fails, just return original terms
            pass
        
        return list(expanded)
    
    def to_boolean(self, query: ProcessedQuery) -> List[str]:
        """
        Convert query to Boolean representation (list of terms).
        
        Returns the lemmatized query terms suitable for Boolean retrieval.
        
        Args:
            query: ProcessedQuery object
            
        Returns:
            List of query terms for Boolean search
        """
        return query.lemmas.copy()
    
    def to_tfidf_vector(self, query: ProcessedQuery) -> Optional[np.ndarray]:
        """
        Convert query to TF-IDF vector representation.
        
        Uses the TFIDFIndex to transform query terms into a TF-IDF weighted vector.
        
        Args:
            query: ProcessedQuery object
            
        Returns:
            TF-IDF vector as numpy array, or None if index not available
        """
        if self.tfidf_index is None:
            return None
        
        # Combine lemmas and expanded terms
        query_terms = query.lemmas.copy()
        if query.expanded_terms:
            query_terms.extend(query.expanded_terms)
        
        # Transform using the TF-IDF index
        return self.tfidf_index.transform_query(query_terms)
    
    def to_bm25_terms(self, query: ProcessedQuery) -> List[str]:
        """
        Convert query to BM25 representation (list of terms).
        
        Returns the lemmatized query terms suitable for BM25 scoring.
        
        Args:
            query: ProcessedQuery object
            
        Returns:
            List of query terms for BM25 search
        """
        # Combine lemmas and expanded terms
        query_terms = query.lemmas.copy()
        if query.expanded_terms:
            query_terms.extend(query.expanded_terms)
        
        return query_terms
    
    def to_embedding(self, query: ProcessedQuery) -> Optional[np.ndarray]:
        """
        Convert query to embedding vector representation.
        
        Uses the EmbeddingIndex to generate a semantic embedding for the query.
        
        Args:
            query: ProcessedQuery object
            
        Returns:
            Embedding vector as numpy array, or None if index not available
        """
        if self.embedding_index is None:
            return None
        
        # Use the original query text for semantic embedding
        # This preserves context better than using preprocessed tokens
        return self.embedding_index.encode_query(query.original)
    
    def process_and_expand(self, query: str, enable_expansion: bool = True) -> ProcessedQuery:
        """
        Process a query and optionally expand it with synonyms.
        
        Convenience method that combines processing and expansion.
        
        Args:
            query: Raw query string
            enable_expansion: Whether to apply query expansion
            
        Returns:
            ProcessedQuery object with expanded terms if enabled
        """
        # Process the query
        processed_query = self.process_query(query)
        
        # Expand if enabled
        if enable_expansion:
            expanded_terms = self.expand_query(processed_query.lemmas)
            # Remove original terms from expanded set
            expanded_terms = [term for term in expanded_terms 
                            if term not in processed_query.lemmas]
            processed_query.expanded_terms = expanded_terms
        
        return processed_query
