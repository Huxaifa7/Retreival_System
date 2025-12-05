"""
Boolean index module for the Enhanced IR System.

This module provides an inverted index implementation for Boolean retrieval
with support for AND, OR, and NOT operators.
"""

import pickle
from typing import List, Set, Dict
from pathlib import Path
from src.models import ProcessedDocument


class BooleanIndex:
    """
    Inverted index for Boolean retrieval.
    
    Maps terms to sets of document IDs containing those terms.
    Supports Boolean search with AND, OR, and NOT operators.
    """
    
    def __init__(self):
        """Initialize an empty Boolean index."""
        self.index: Dict[str, Set[int]] = {}
        self.doc_ids: Set[int] = set()
    
    def build(self, documents: List[ProcessedDocument]) -> None:
        """
        Build inverted index from processed documents.
        
        Creates a mapping from each term to the set of document IDs
        containing that term. Uses lemmatized tokens for indexing.
        
        Args:
            documents: List of ProcessedDocument objects to index
        """
        # Clear existing index
        self.index = {}
        self.doc_ids = set()
        
        for doc in documents:
            # Track document ID
            self.doc_ids.add(doc.id)
            
            # Index lemmatized tokens
            for term in doc.lemmas:
                if term not in self.index:
                    self.index[term] = set()
                self.index[term].add(doc.id)
            
            # Also index n-grams as single terms
            for ngram in doc.ngrams:
                if ngram not in self.index:
                    self.index[ngram] = set()
                self.index[ngram].add(doc.id)
    
    def search(self, query_terms: List[str], operator: str = "AND") -> Set[int]:
        """
        Search the index using Boolean operators.
        
        Supports three operators:
        - AND: Returns documents containing ALL query terms
        - OR: Returns documents containing ANY query term
        - NOT: Returns documents NOT containing the query term (first term only)
        
        Args:
            query_terms: List of search terms (lemmatized)
            operator: Boolean operator - "AND", "OR", or "NOT"
            
        Returns:
            Set of document IDs matching the query
            
        Raises:
            ValueError: If operator is not one of AND, OR, NOT
        """
        operator = operator.upper()
        
        if operator not in ["AND", "OR", "NOT"]:
            raise ValueError(f"Invalid operator: {operator}. Must be AND, OR, or NOT")
        
        if not query_terms:
            return set()
        
        if operator == "AND":
            # Start with documents containing the first term
            if query_terms[0] not in self.index:
                return set()
            
            result = self.index[query_terms[0]].copy()
            
            # Intersect with documents containing each subsequent term
            for term in query_terms[1:]:
                if term in self.index:
                    result = result.intersection(self.index[term])
                else:
                    # If any term is not in index, no documents match
                    return set()
            
            return result
        
        elif operator == "OR":
            # Union of all documents containing any query term
            result = set()
            for term in query_terms:
                if term in self.index:
                    result = result.union(self.index[term])
            
            return result
        
        elif operator == "NOT":
            # Return all documents NOT containing the first term
            if query_terms[0] in self.index:
                return self.doc_ids - self.index[query_terms[0]]
            else:
                # If term not in index, all documents match (none contain it)
                return self.doc_ids.copy()
    
    def save(self, file_path: str) -> None:
        """
        Save the index to disk using pickle.
        
        Args:
            file_path: Path to save the index file
        """
        # Create directory if it doesn't exist
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save index and doc_ids
        data = {
            'index': self.index,
            'doc_ids': self.doc_ids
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
        
        self.index = data['index']
        self.doc_ids = data['doc_ids']
