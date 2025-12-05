"""
BM25 index module for the Enhanced IR System.

This module provides a BM25 (Best Matching 25) index implementation for
document retrieval with probabilistic ranking based on term frequencies
and document lengths.
"""

import pickle
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from rank_bm25 import BM25Okapi
from src.models import ProcessedDocument


class BM25Index:
    """
    BM25 index for probabilistic document retrieval.
    
    Uses the rank-bm25 library to implement BM25Okapi scoring.
    Stores term frequencies and document lengths for BM25 computation.
    """
    
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        """
        Initialize an empty BM25 index.
        
        Args:
            k1: Term frequency saturation parameter (default: 1.5)
            b: Document length normalization parameter (default: 0.75)
        """
        self.k1 = k1
        self.b = b
        self.bm25: Optional[BM25Okapi] = None
        self.doc_ids: List[int] = []
        self.doc_id_to_idx: Dict[int, int] = {}
        self.corpus: List[List[str]] = []  # Tokenized documents
        self.term_frequencies: Dict[int, Dict[str, int]] = {}  # doc_id -> {term: freq}
        self.doc_lengths: Dict[int, int] = {}  # doc_id -> document length

    def build(self, documents: List[ProcessedDocument]) -> None:
        """
        Build BM25 index from processed documents.
        
        Creates a BM25Okapi index using the rank-bm25 library.
        Stores term frequencies and document lengths for each document.
        
        Args:
            documents: List of ProcessedDocument objects to index
        """
        if not documents:
            self.bm25 = None
            self.doc_ids = []
            self.doc_id_to_idx = {}
            self.corpus = []
            self.term_frequencies = {}
            self.doc_lengths = {}
            return
        
        # Store document IDs and create mapping
        self.doc_ids = [doc.id for doc in documents]
        self.doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        
        # Build corpus from lemmas and n-grams
        self.corpus = []
        self.term_frequencies = {}
        self.doc_lengths = {}
        
        for doc in documents:
            # Combine lemmas and n-grams into token list
            # Replace spaces in n-grams with underscores to treat them as single tokens
            ngrams_as_tokens = [ngram.replace(' ', '_') for ngram in doc.ngrams]
            tokens = doc.lemmas + ngrams_as_tokens
            self.corpus.append(tokens)
            
            # Store document length
            self.doc_lengths[doc.id] = len(tokens)
            
            # Compute term frequencies for this document
            term_freq: Dict[str, int] = {}
            for term in tokens:
                term_freq[term] = term_freq.get(term, 0) + 1
            self.term_frequencies[doc.id] = term_freq
        
        # Create BM25 index using rank-bm25
        self.bm25 = BM25Okapi(self.corpus, k1=self.k1, b=self.b)
    
    def score(self, query_terms: List[str], doc_id: int) -> float:
        """
        Compute BM25 score for a document given query terms.
        
        Args:
            query_terms: List of preprocessed query terms (lemmas and n-grams)
            doc_id: Document identifier
            
        Returns:
            BM25 score for the document, or 0.0 if document not found
        """
        if self.bm25 is None or doc_id not in self.doc_id_to_idx:
            return 0.0
        
        # Replace spaces in n-grams with underscores to match indexing
        processed_terms = [term.replace(' ', '_') if ' ' in term else term for term in query_terms]
        
        # Get all scores for the query
        scores = self.bm25.get_scores(processed_terms)
        
        # Return score for the specific document
        idx = self.doc_id_to_idx[doc_id]
        return float(scores[idx])
    
    def search(self, query_terms: List[str], k: int = 10) -> List[Tuple[int, float]]:
        """
        Search for documents matching the query.
        
        Computes BM25 scores for all documents and returns the top-k
        most relevant documents.
        
        Args:
            query_terms: List of preprocessed query terms (lemmas and n-grams)
            k: Number of top results to return
            
        Returns:
            List of (doc_id, score) tuples sorted by score descending
        """
        if self.bm25 is None or not query_terms:
            return []
        
        # Replace spaces in n-grams with underscores to match indexing
        processed_terms = [term.replace(' ', '_') if ' ' in term else term for term in query_terms]
        
        # Get BM25 scores for all documents
        scores = self.bm25.get_scores(processed_terms)
        
        # Create list of (doc_id, score) tuples
        results = [(self.doc_ids[idx], float(scores[idx])) 
                   for idx in range(len(self.doc_ids))]
        
        # Sort by score descending and return top-k
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results[:k]
    
    def get_term_frequency(self, doc_id: int, term: str) -> int:
        """
        Get the term frequency for a term in a specific document.
        
        Args:
            doc_id: Document identifier
            term: The term to look up
            
        Returns:
            Term frequency count, or 0 if term/document not found
        """
        if doc_id not in self.term_frequencies:
            return 0
        return self.term_frequencies[doc_id].get(term, 0)
    
    def get_document_length(self, doc_id: int) -> int:
        """
        Get the length (number of tokens) of a document.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Document length, or 0 if document not found
        """
        return self.doc_lengths.get(doc_id, 0)
    
    def get_average_document_length(self) -> float:
        """
        Get the average document length across the corpus.
        
        Returns:
            Average document length, or 0.0 if no documents
        """
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)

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
            'k1': self.k1,
            'b': self.b,
            'bm25': self.bm25,
            'doc_ids': self.doc_ids,
            'doc_id_to_idx': self.doc_id_to_idx,
            'corpus': self.corpus,
            'term_frequencies': self.term_frequencies,
            'doc_lengths': self.doc_lengths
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
        
        self.k1 = data['k1']
        self.b = data['b']
        self.bm25 = data['bm25']
        self.doc_ids = data['doc_ids']
        self.doc_id_to_idx = data['doc_id_to_idx']
        self.corpus = data['corpus']
        self.term_frequencies = data['term_frequencies']
        self.doc_lengths = data['doc_lengths']
