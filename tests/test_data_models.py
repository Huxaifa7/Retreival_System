"""
Property-based tests for data models and parsing.

Tests verify that data models correctly handle various inputs and that
parsing operations preserve all required fields.
"""

import json
import csv
import tempfile
from pathlib import Path
from hypothesis import given, strategies as st, settings, HealthCheck
from hypothesis.strategies import composite
from src.models import Article, Entity, ProcessedDocument, ProcessedQuery, SearchResult


# Custom Hypothesis strategies for generating test data
@composite
def article_dict_strategy(draw):
    """Generate a dictionary representing an article with all required fields."""
    return {
        "id": draw(st.integers(min_value=0, max_value=100000)),
        "title": draw(st.text(min_size=1, max_size=200, alphabet=st.characters(blacklist_categories=('Cs', 'Cc')))),
        "content": draw(st.text(min_size=10, max_size=1000, alphabet=st.characters(blacklist_categories=('Cs', 'Cc')))),
        "metadata": draw(st.dictionaries(
            st.text(min_size=1, max_size=20, alphabet=st.characters(min_codepoint=32, max_codepoint=126)),
            st.text(min_size=0, max_size=50, alphabet=st.characters(min_codepoint=32, max_codepoint=126)),
            min_size=0,
            max_size=5
        ))
    }


@composite
def article_list_strategy(draw):
    """Generate a list of article dictionaries."""
    return draw(st.lists(article_dict_strategy(), min_size=1, max_size=10))


def parse_csv_file(file_path: str):
    """Parse a CSV file and return a list of Article objects."""
    articles = []
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Convert id to int, handle metadata as JSON string if present
            article_id = int(row['id'])
            title = row['title']
            content = row['content']
            
            # Parse metadata if it exists
            metadata = {}
            if 'metadata' in row and row['metadata']:
                try:
                    metadata = json.loads(row['metadata'])
                except json.JSONDecodeError:
                    metadata = {}
            
            articles.append(Article(
                id=article_id,
                title=title,
                content=content,
                metadata=metadata,
                raw_text=content
            ))
    return articles


def parse_json_file(file_path: str):
    """Parse a JSON file and return a list of Article objects."""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    articles = []
    for item in data:
        articles.append(Article(
            id=item['id'],
            title=item['title'],
            content=item['content'],
            metadata=item.get('metadata', {}),
            raw_text=item['content']
        ))
    return articles


# Feature: enhanced-ir-system, Property 1: File parsing completeness
# Validates: Requirements 1.1
@settings(suppress_health_check=[HealthCheck.too_slow])
@given(articles_data=article_list_strategy())
def test_csv_parsing_completeness(articles_data):
    """
    Property 1: File parsing completeness (CSV)
    
    For any valid CSV file containing articles with title, content, and metadata fields,
    parsing should extract all three fields for each article.
    """
    # Create a temporary CSV file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, newline='', encoding='utf-8') as f:
        fieldnames = ['id', 'title', 'content', 'metadata']
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for article_data in articles_data:
            # Write metadata as JSON string
            row = {
                'id': article_data['id'],
                'title': article_data['title'],
                'content': article_data['content'],
                'metadata': json.dumps(article_data['metadata'])
            }
            writer.writerow(row)
        
        temp_path = f.name
    
    try:
        # Parse the CSV file
        parsed_articles = parse_csv_file(temp_path)
        
        # Verify all articles were parsed
        assert len(parsed_articles) == len(articles_data), \
            f"Expected {len(articles_data)} articles, got {len(parsed_articles)}"
        
        # Verify each article has all required fields
        for i, (original, parsed) in enumerate(zip(articles_data, parsed_articles)):
            assert parsed.id == original['id'], \
                f"Article {i}: ID mismatch"
            assert parsed.title == original['title'], \
                f"Article {i}: Title mismatch"
            assert parsed.content == original['content'], \
                f"Article {i}: Content mismatch"
            assert parsed.metadata == original['metadata'], \
                f"Article {i}: Metadata mismatch"
    finally:
        # Clean up temporary file
        Path(temp_path).unlink(missing_ok=True)


# Feature: enhanced-ir-system, Property 1: File parsing completeness
# Validates: Requirements 1.1
@given(articles_data=article_list_strategy())
def test_json_parsing_completeness(articles_data):
    """
    Property 1: File parsing completeness (JSON)
    
    For any valid JSON file containing articles with title, content, and metadata fields,
    parsing should extract all three fields for each article.
    """
    # Create a temporary JSON file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(articles_data, f)
        temp_path = f.name
    
    try:
        # Parse the JSON file
        parsed_articles = parse_json_file(temp_path)
        
        # Verify all articles were parsed
        assert len(parsed_articles) == len(articles_data), \
            f"Expected {len(articles_data)} articles, got {len(parsed_articles)}"
        
        # Verify each article has all required fields
        for i, (original, parsed) in enumerate(zip(articles_data, parsed_articles)):
            assert parsed.id == original['id'], \
                f"Article {i}: ID mismatch"
            assert parsed.title == original['title'], \
                f"Article {i}: Title mismatch"
            assert parsed.content == original['content'], \
                f"Article {i}: Content mismatch"
            assert parsed.metadata == original['metadata'], \
                f"Article {i}: Metadata mismatch"
    finally:
        # Clean up temporary file
        Path(temp_path).unlink(missing_ok=True)
