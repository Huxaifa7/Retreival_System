"""
Reranker module for the Enhanced IR System.

This module provides reranking functionality to refine initial retrieval
results using semantic similarity, and utilities for generating snippets
and highlighting query terms and entities.
"""

import re
import numpy as np
from typing import List, Tuple, Dict, Optional
from src.models import Entity, ProcessedDocument, Article
from src.embedding_index import EmbeddingIndex


class Reranker:
    """
    Reranker for refining initial retrieval results.
    
    Uses embedding-based semantic similarity to rerank top-N results
    from initial retrieval, and provides utilities for snippet generation
    and term highlighting.
    """
    
    def __init__(self, embedding_index: EmbeddingIndex, documents: Dict[int, ProcessedDocument]):
        """
        Initialize the reranker.
        
        Args:
            embedding_index: EmbeddingIndex instance for computing semantic similarity
            documents: Dictionary mapping document IDs to ProcessedDocument objects
        """
        self.embedding_index = embedding_index
        self.documents = documents
    
    def rerank(
        self,
        initial_results: List[Tuple[int, float]],
        query_embedding: np.ndarray,
        top_n: int = 20
    ) -> List[Tuple[int, float]]:
        """
        Rerank top-N results using embedding similarity.
        
        Applies semantic similarity reranking using embeddings to refine
        the initial retrieval results. Computes cosine similarity between
        the query embedding and document embeddings for the top-N results.
        
        Args:
            initial_results: List of (doc_id, score) tuples from initial retrieval
            query_embedding: Query embedding vector
            top_n: Number of top results to rerank (default: 20)
            
        Returns:
            List of (doc_id, score) tuples reranked by embedding similarity,
            sorted by score descending
        """
        if not initial_results:
            return []
        
        # Take top-N results for reranking
        top_results = initial_results[:top_n]
        
        # Compute embedding similarity for each result
        reranked = []
        for doc_id, _ in top_results:
            # Compute semantic similarity using embeddings
            similarity = self.embedding_index.compute_similarity(query_embedding, doc_id)
            reranked.append((doc_id, similarity))
        
        # Sort by new similarity scores in descending order
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        # Append remaining results (beyond top_n) unchanged
        if len(initial_results) > top_n:
            reranked.extend(initial_results[top_n:])
        
        return reranked
    
    def highlight_terms(
        self,
        text: str,
        query_terms: List[str],
        entities: List[Entity]
    ) -> str:
        """
        Highlight query terms and named entities in text.
        
        Marks query terms and entities with special markers for display.
        Query terms are wrapped in **term** and entities in <<entity>>.
        
        Args:
            text: Text to highlight
            query_terms: List of query terms to highlight (case-insensitive)
            entities: List of Entity objects to highlight
            
        Returns:
            Text with highlighted terms and entities
        """
        if not text:
            return text
        
        # Create a list of (start, end, type, text) tuples for all highlights
        highlights = []
        
        # Add query terms (case-insensitive matching)
        text_lower = text.lower()
        for term in query_terms:
            if not term:
                continue
            term_lower = term.lower()
            # Find all occurrences of the term
            start = 0
            while True:
                pos = text_lower.find(term_lower, start)
                if pos == -1:
                    break
                # Check word boundaries to avoid partial matches
                if (pos == 0 or not text[pos-1].isalnum()) and \
                   (pos + len(term) >= len(text) or not text[pos + len(term)].isalnum()):
                    highlights.append((pos, pos + len(term), 'term', text[pos:pos + len(term)]))
                start = pos + 1
        
        # Add entities
        for entity in entities:
            # Verify entity positions are valid
            if 0 <= entity.start < entity.end <= len(text):
                highlights.append((entity.start, entity.end, 'entity', entity.text))
        
        # Sort by start position
        highlights.sort(key=lambda x: x[0])
        
        # Merge overlapping highlights (prefer entities over terms)
        merged = []
        for highlight in highlights:
            if not merged:
                merged.append(highlight)
            else:
                last = merged[-1]
                # Check for overlap
                if highlight[0] < last[1]:
                    # Overlapping - keep the one with higher priority (entity > term)
                    if highlight[2] == 'entity' and last[2] == 'term':
                        merged[-1] = highlight
                    # If same type or term overlaps entity, keep the first one
                else:
                    merged.append(highlight)
        
        # Build highlighted text
        if not merged:
            return text
        
        result = []
        last_end = 0
        
        for start, end, htype, htext in merged:
            # Add text before highlight
            if start > last_end:
                result.append(text[last_end:start])
            
            # Add highlighted text
            if htype == 'term':
                result.append(f"**{htext}**")
            else:  # entity
                result.append(f"<<{htext}>>")
            
            last_end = end
        
        # Add remaining text
        if last_end < len(text):
            result.append(text[last_end:])
        
        return ''.join(result)
    
    def generate_snippet(
        self,
        text: str,
        query_terms: List[str],
        max_length: int = 200
    ) -> str:
        """
        Generate a text snippet containing query terms with context.
        
        Extracts a relevant excerpt from the text that contains query terms
        with surrounding context. If multiple query terms are found, prioritizes
        the section with the most query term occurrences.
        
        Args:
            text: Full text to extract snippet from
            query_terms: List of query terms to find
            max_length: Maximum length of the snippet in characters (default: 200)
            
        Returns:
            Text excerpt containing query terms with context. If no query terms
            are found, returns the beginning of the text up to max_length.
        """
        if not text:
            return ""
        
        if not query_terms:
            # No query terms - return beginning of text
            if len(text) <= max_length:
                return text
            return text[:max_length].rsplit(' ', 1)[0] + "..."
        
        # Find all occurrences of query terms (case-insensitive)
        text_lower = text.lower()
        term_positions = []
        
        for term in query_terms:
            if not term:
                continue
            term_lower = term.lower()
            start = 0
            while True:
                pos = text_lower.find(term_lower, start)
                if pos == -1:
                    break
                # Check word boundaries
                if (pos == 0 or not text[pos-1].isalnum()) and \
                   (pos + len(term) >= len(text) or not text[pos + len(term)].isalnum()):
                    term_positions.append(pos)
                start = pos + 1
        
        if not term_positions:
            # No query terms found - return beginning of text
            if len(text) <= max_length:
                return text
            return text[:max_length].rsplit(' ', 1)[0] + "..."
        
        # Find the best window that contains the most query terms
        # Use a sliding window approach
        term_positions.sort()
        
        # Find the window with the most term occurrences
        best_start = 0
        best_count = 0
        
        for i, pos in enumerate(term_positions):
            # Count terms within max_length window starting from this position
            window_end = pos + max_length
            count = sum(1 for p in term_positions[i:] if p < window_end)
            if count > best_count:
                best_count = count
                best_start = pos
        
        # Center the snippet around the best position
        snippet_start = max(0, best_start - max_length // 4)
        snippet_end = min(len(text), snippet_start + max_length)
        
        # Adjust to word boundaries
        if snippet_start > 0:
            # Find the start of the next word
            while snippet_start < len(text) and text[snippet_start].isalnum():
                snippet_start += 1
            while snippet_start < len(text) and not text[snippet_start].isalnum():
                snippet_start += 1
        
        if snippet_end < len(text):
            # Find the end of the current word
            while snippet_end > snippet_start and text[snippet_end - 1].isalnum():
                snippet_end -= 1
        
        # Extract snippet
        snippet = text[snippet_start:snippet_end].strip()
        
        # Add ellipsis if needed
        if snippet_start > 0:
            snippet = "..." + snippet
        if snippet_end < len(text):
            snippet = snippet + "..."
        
        return snippet
    
    def rerank_and_generate_results(
        self,
        initial_results: List[Tuple[int, float]],
        query_embedding: np.ndarray,
        query_terms: List[str],
        top_n: int = 20,
        max_snippet_length: int = 200
    ) -> List[Dict]:
        """
        Rerank results and generate enriched result objects with snippets.
        
        Convenience method that combines reranking with snippet generation
        and term highlighting.
        
        Args:
            initial_results: List of (doc_id, score) tuples from initial retrieval
            query_embedding: Query embedding vector
            query_terms: List of query terms for highlighting
            top_n: Number of top results to rerank (default: 20)
            max_snippet_length: Maximum snippet length (default: 200)
            
        Returns:
            List of dictionaries containing doc_id, score, title, snippet,
            and highlighted_snippet for each result
        """
        # Rerank results
        reranked = self.rerank(initial_results, query_embedding, top_n)
        
        # Generate enriched results
        enriched_results = []
        for doc_id, score in reranked:
            if doc_id not in self.documents:
                continue
            
            doc = self.documents[doc_id]
            article = doc.original
            
            # Generate snippet from content
            snippet = self.generate_snippet(
                article.content,
                query_terms,
                max_snippet_length
            )
            
            # Highlight terms in snippet
            highlighted_snippet = self.highlight_terms(
                snippet,
                query_terms,
                doc.entities
            )
            
            enriched_results.append({
                'doc_id': doc_id,
                'score': score,
                'title': article.title,
                'snippet': snippet,
                'highlighted_snippet': highlighted_snippet,
                'entities': doc.entities
            })
        
        return enriched_results
