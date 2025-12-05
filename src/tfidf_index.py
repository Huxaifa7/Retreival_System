"""
TF-IDF index module for the Enhanced IR System.

This module provides a TF-IDF (Term Frequency-Inverse Document Frequency) index
implementation for document retrieval with support for entity weight boosting
and cosine similarity computation.
"""

import pickle
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.models import ProcessedDocument, Entity


class TFIDFIndex:
    """
    TF-IDF index for document retrieval.
    
    Uses scikit-learn's TfidfVectorizer to compute TF-IDF weighted vectors
    for documents. Supports entity weight boosting where terms identified
    as named entities receive higher weights.
    """
    
    def __init__(self, entity_boost_factor: float = 2.0):
        """
        Initialize an empty TF-IDF index.
        
        Args:
            entity_boost_factor: Multiplier for entity term weights (default: 2.0)
        """
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.doc_ids: List[int] = []
        self.doc_id_to_idx: Dict[int, int] = {}
        self.entity_boost_factor = entity_boost_factor
        self.entity_terms: Dict[int, Set[str]] = {}  # doc_id -> set of entity terms
        self.boosted_matrix: Optional[np.ndarray] = None
    
    def build(self, documents: List[ProcessedDocument]) -> None:
        """
        Build TF-IDF index from processed documents.
        
        Creates TF-IDF weighted vectors for all documents using scikit-learn's
        TfidfVectorizer. Entity terms receive boosted weights.
        
        Args:
            documents: List of ProcessedDocument objects to index
        """
        if not documents:
            self.vectorizer = None
            self.tfidf_matrix = None
            self.doc_ids = []
            self.doc_id_to_idx = {}
            self.entity_terms = {}
            self.boosted_matrix = None
            return
        
        # Store document IDs and create mapping
        self.doc_ids = [doc.id for doc in documents]
        self.doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        
        # Extract entity terms for each document
        self.entity_terms = {}
        for doc in documents:
            entity_text_set = set()
            for entity in doc.entities:
                # Add entity text as lowercase tokens
                entity_tokens = entity.text.lower().split()
                entity_text_set.update(entity_tokens)
            self.entity_terms[doc.id] = entity_text_set
        
        # Prepare document texts from lemmas and n-grams
        doc_texts = []
        for doc in documents:
            # Combine lemmas and n-grams into a single text
            # Replace spaces in n-grams with underscores to treat them as single tokens
            ngrams_as_tokens = [ngram.replace(' ', '_') for ngram in doc.ngrams]
            text_parts = doc.lemmas + ngrams_as_tokens
            doc_texts.append(' '.join(text_parts))
        
        # Create and fit TF-IDF vectorizer
        # Use a custom tokenizer that splits on whitespace to preserve n-grams
        # The default token_pattern doesn't handle multi-word tokens well
        self.vectorizer = TfidfVectorizer(
            lowercase=False,  # Already preprocessed
            tokenizer=lambda x: x.split(),  # Simple whitespace tokenizer
            token_pattern=None,  # Disable default pattern when using tokenizer
            norm='l2'  # L2 normalization for cosine similarity
        )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(doc_texts).toarray()
        
        # Apply entity weight boosting
        self._apply_entity_boosting(documents)
    
    def _apply_entity_boosting(self, documents: List[ProcessedDocument]) -> None:
        """
        Apply weight boosting to entity terms in the TF-IDF matrix.
        
        Terms identified as named entities receive higher weights by
        multiplying their TF-IDF scores by the entity_boost_factor.
        
        Args:
            documents: List of ProcessedDocument objects
        """
        if self.tfidf_matrix is None or self.vectorizer is None:
            return
        
        # Create a copy of the matrix for boosting
        self.boosted_matrix = self.tfidf_matrix.copy()
        
        # Get feature names (terms) from vectorizer
        feature_names = self.vectorizer.get_feature_names_out()
        
        # For each document, boost entity terms
        for doc in documents:
            doc_idx = self.doc_id_to_idx.get(doc.id)
            if doc_idx is None:
                continue
            
            entity_text_set = self.entity_terms.get(doc.id, set())
            
            # Find indices of entity terms in the feature names
            for term_idx, term in enumerate(feature_names):
                # Check if any token in the term is an entity
                term_tokens = term.lower().split()
                if any(token in entity_text_set for token in term_tokens):
                    # Boost the weight
                    self.boosted_matrix[doc_idx, term_idx] *= self.entity_boost_factor
        
        # Re-normalize rows after boosting to maintain unit vectors
        row_norms = np.linalg.norm(self.boosted_matrix, axis=1, keepdims=True)
        # Avoid division by zero
        row_norms[row_norms == 0] = 1
        self.boosted_matrix = self.boosted_matrix / row_norms

    
    def get_vector(self, doc_id: int, use_boosted: bool = True) -> Optional[np.ndarray]:
        """
        Retrieve the TF-IDF vector for a document.
        
        Args:
            doc_id: Document identifier
            use_boosted: If True, return the entity-boosted vector (default: True)
            
        Returns:
            TF-IDF vector as numpy array, or None if document not found
        """
        if doc_id not in self.doc_id_to_idx:
            return None
        
        idx = self.doc_id_to_idx[doc_id]
        
        if use_boosted and self.boosted_matrix is not None:
            return self.boosted_matrix[idx].copy()
        elif self.tfidf_matrix is not None:
            return self.tfidf_matrix[idx].copy()
        
        return None
    
    def compute_similarity(self, query_vector: np.ndarray, doc_id: int, 
                          use_boosted: bool = True) -> float:
        """
        Compute cosine similarity between a query vector and a document.
        
        Args:
            query_vector: TF-IDF vector for the query
            doc_id: Document identifier
            use_boosted: If True, use the entity-boosted document vector
            
        Returns:
            Cosine similarity score (0 to 1), or 0.0 if document not found
        """
        doc_vector = self.get_vector(doc_id, use_boosted=use_boosted)
        
        if doc_vector is None:
            return 0.0
        
        # Ensure vectors are 2D for sklearn's cosine_similarity
        query_2d = query_vector.reshape(1, -1)
        doc_2d = doc_vector.reshape(1, -1)
        
        similarity = cosine_similarity(query_2d, doc_2d)[0, 0]
        return float(similarity)
    
    def transform_query(self, query_terms: List[str]) -> Optional[np.ndarray]:
        """
        Transform query terms into a TF-IDF vector.
        
        Args:
            query_terms: List of preprocessed query terms (lemmas and n-grams)
            
        Returns:
            TF-IDF vector for the query, or None if vectorizer not fitted
        """
        if self.vectorizer is None:
            return None
        
        # Replace spaces in n-grams with underscores to match indexing
        processed_terms = [term.replace(' ', '_') if ' ' in term else term for term in query_terms]
        
        # Join terms into a single text
        query_text = ' '.join(processed_terms)
        
        # Transform using the fitted vectorizer
        query_vector = self.vectorizer.transform([query_text]).toarray()[0]
        
        return query_vector
    
    def search(self, query_terms: List[str], k: int = 10, 
               use_boosted: bool = True) -> List[Tuple[int, float]]:
        """
        Search for documents similar to the query.
        
        Computes cosine similarity between the query and all documents,
        returning the top-k most similar documents.
        
        Args:
            query_terms: List of preprocessed query terms (lemmas)
            k: Number of top results to return
            use_boosted: If True, use entity-boosted document vectors
            
        Returns:
            List of (doc_id, score) tuples sorted by score descending
        """
        query_vector = self.transform_query(query_terms)
        
        if query_vector is None:
            return []
        
        # Get the appropriate matrix
        matrix = self.boosted_matrix if use_boosted and self.boosted_matrix is not None else self.tfidf_matrix
        
        if matrix is None:
            return []
        
        # Compute similarities with all documents
        query_2d = query_vector.reshape(1, -1)
        similarities = cosine_similarity(query_2d, matrix)[0]
        
        # Create list of (doc_id, score) tuples
        results = [(self.doc_ids[idx], float(similarities[idx])) 
                   for idx in range(len(self.doc_ids))]
        
        # Sort by score descending and return top-k
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:k]
    
    def get_idf(self, term: str) -> float:
        """
        Get the IDF (Inverse Document Frequency) weight for a term.
        
        Args:
            term: The term to look up
            
        Returns:
            IDF weight for the term, or 0.0 if term not in vocabulary
        """
        if self.vectorizer is None:
            return 0.0
        
        vocabulary = self.vectorizer.vocabulary_
        if term not in vocabulary:
            return 0.0
        
        term_idx = vocabulary[term]
        return float(self.vectorizer.idf_[term_idx])
    
    def save(self, file_path: str) -> None:
        """
        Save the index to disk using pickle.
        
        Args:
            file_path: Path to save the index file
        """
        # Create directory if it doesn't exist
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save all index data
        data = {
            'vectorizer': self.vectorizer,
            'tfidf_matrix': self.tfidf_matrix,
            'boosted_matrix': self.boosted_matrix,
            'doc_ids': self.doc_ids,
            'doc_id_to_idx': self.doc_id_to_idx,
            'entity_boost_factor': self.entity_boost_factor,
            'entity_terms': self.entity_terms
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, file_path: str) -> None:
        """
        Load the index from disk.
        
        Args:
            file_path: Path to the saved index file
            
        Raises:
            FileNotFoundError: If the index file doesn't exist
        """
        if not Path(file_path).exists():
            raise FileNotFoundError(f"Index file not found: {file_path}")
        
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        self.vectorizer = data['vectorizer']
        self.tfidf_matrix = data['tfidf_matrix']
        self.boosted_matrix = data['boosted_matrix']
        self.doc_ids = data['doc_ids']
        self.doc_id_to_idx = data['doc_id_to_idx']
        self.entity_boost_factor = data['entity_boost_factor']
        self.entity_terms = data['entity_terms']
