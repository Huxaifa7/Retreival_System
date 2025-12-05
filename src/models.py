"""
Data models for the Enhanced Information Retrieval System.

This module defines the core data structures used throughout the IR system,
including articles, processed documents, entities, queries, and search results.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class Article:
    """
    Represents a news article with metadata.
    
    Attributes:
        id: Unique identifier for the article
        title: Article title
        content: Main article content/body text
        metadata: Additional metadata (author, date, source, etc.)
        raw_text: Original unprocessed text
    """
    id: int
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    raw_text: str = ""


@dataclass
class Entity:
    """
    Represents a named entity identified in text.
    
    Attributes:
        text: The entity text/surface form
        label: Entity type (PERSON, ORG, LOC, etc.)
        start: Start character position in original text
        end: End character position in original text
    """
    text: str
    label: str
    start: int
    end: int


@dataclass
class ProcessedDocument:
    """
    Represents a document after preprocessing.
    
    Attributes:
        id: Document identifier (matches Article.id)
        tokens: List of tokenized words
        lemmas: List of lemmatized tokens
        entities: List of named entities found in the document
        ngrams: List of n-gram phrases extracted from the document
        original: Reference to the original Article
    """
    id: int
    tokens: List[str]
    lemmas: List[str]
    entities: List[Entity]
    ngrams: List[str]
    original: Article


@dataclass
class ProcessedQuery:
    """
    Represents a query after preprocessing.
    
    Attributes:
        original: Original query string
        tokens: List of tokenized query terms
        lemmas: List of lemmatized query terms
        entities: List of named entities in the query
        expanded_terms: Additional terms from query expansion (synonyms, etc.)
    """
    original: str
    tokens: List[str]
    lemmas: List[str]
    entities: List[Entity]
    expanded_terms: List[str] = field(default_factory=list)


@dataclass
class SearchResult:
    """
    Represents a single search result.
    
    Attributes:
        doc_id: Document identifier
        score: Relevance score
        title: Document title
        snippet: Text excerpt with context around query terms
        highlighted_entities: Named entities found in the result
    """
    doc_id: int
    score: float
    title: str
    snippet: str
    highlighted_entities: List[Entity] = field(default_factory=list)
