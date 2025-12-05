"""
Property-based tests for data ingestion module.

Tests validate correctness properties for article loading, validation,
deduplication, and storage operations.
"""

import json
import csv
import tempfile
from pathlib import Path
from hypothesis import given, strategies as st, assume, settings, HealthCheck
from hypothesis.strategies import composite
from src.data_ingestion import DataIngestion
from src.models import Article


# Custom strategies for generating test data

@composite
def article_dict_strategy(draw, allow_missing=False):
    """
    Generate article dictionaries for testing.
    
    Args:
        allow_missing: If True, may omit required fields
    """
    article = {}
    
    if not allow_missing or draw(st.booleans()):
        article['title'] = draw(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), 
                                        min_size=0, max_size=50))
    
    if not allow_missing or draw(st.booleans()):
        article['content'] = draw(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126),
                                          min_size=0, max_size=200))
    
    # Add optional metadata fields
    if draw(st.booleans()):
        article['author'] = draw(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126),
                                         min_size=0, max_size=30))
    if draw(st.booleans()):
        article['date'] = draw(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126),
                                       min_size=0, max_size=20))
    if draw(st.booleans()):
        article['source'] = draw(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126),
                                         min_size=0, max_size=30))
    
    return article


@composite
def article_list_strategy(draw, min_size=0, max_size=10):
    """Generate list of article dictionaries."""
    return draw(st.lists(
        article_dict_strategy(),
        min_size=min_size,
        max_size=max_size
    ))


# Property 2: Missing value handling
# Feature: enhanced-ir-system, Property 2: Missing value handling

@given(article_dict_strategy(allow_missing=True))
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_missing_value_handling(article_data):
    """
    **Feature: enhanced-ir-system, Property 2: Missing value handling**
    **Validates: Requirements 1.2**
    
    For any article with missing fields, the ingestion system should handle it 
    gracefully without throwing exceptions and use default values.
    """
    ingestion = DataIngestion()
    
    # This should not raise an exception
    try:
        result = ingestion._handle_missing_values(article_data.copy())
        
        # Verify default values are provided for missing fields
        assert 'title' in result
        assert 'content' in result
        assert 'metadata' in result
        
        # Verify types are correct
        assert isinstance(result['title'], str)
        assert isinstance(result['content'], str)
        assert isinstance(result['metadata'], dict)
        
        # If original had values, they should be preserved
        if 'title' in article_data and article_data['title'] is not None:
            assert result['title'] == article_data['title']
        if 'content' in article_data and article_data['content'] is not None:
            assert result['content'] == article_data['content']
            
    except Exception as e:
        # Should not raise exceptions
        assert False, f"Missing value handling raised exception: {e}"


@given(st.lists(article_dict_strategy(allow_missing=True), min_size=1, max_size=5))
def test_missing_value_handling_in_json_load(articles_data):
    """
    Test that missing values are handled gracefully when loading from JSON files.
    """
    ingestion = DataIngestion()
    
    # Create temporary JSON file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        json.dump(articles_data, f)
        temp_path = f.name
    
    try:
        # This should not raise an exception even with missing fields
        articles = ingestion.load_articles(temp_path, format='json')
        
        # All loaded articles should have required fields
        for article in articles:
            assert isinstance(article.title, str)
            assert isinstance(article.content, str)
            assert isinstance(article.metadata, dict)
            
    except Exception as e:
        # Should handle gracefully
        assert False, f"Loading articles with missing values raised exception: {e}"
    finally:
        # Cleanup
        Path(temp_path).unlink(missing_ok=True)



# Property 3: Deduplication correctness
# Feature: enhanced-ir-system, Property 3: Deduplication correctness

@given(st.lists(article_dict_strategy(), min_size=1, max_size=10))
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_deduplication_correctness(articles_data):
    """
    **Feature: enhanced-ir-system, Property 3: Deduplication correctness**
    **Validates: Requirements 1.3**
    
    For any list of articles containing duplicates based on content hash, 
    the deduplication process should return only unique articles with no 
    content hash appearing twice.
    """
    ingestion = DataIngestion()
    
    # Create articles with some duplicates
    articles = []
    for i, data in enumerate(articles_data):
        article = Article(
            id=i,
            title=data.get('title', ''),
            content=data.get('content', ''),
            metadata={k: v for k, v in data.items() if k not in ['title', 'content']},
            raw_text=f"{data.get('title', '')}\n\n{data.get('content', '')}"
        )
        articles.append(article)
    
    # Add some explicit duplicates by repeating articles
    if len(articles) > 0:
        # Duplicate the first article
        duplicate = Article(
            id=len(articles),
            title=articles[0].title,
            content=articles[0].content,
            metadata=articles[0].metadata.copy(),
            raw_text=articles[0].raw_text
        )
        articles.append(duplicate)
    
    # Remove duplicates
    unique_articles = ingestion.remove_duplicates(articles)
    
    # Verify no content hash appears twice
    seen_hashes = set()
    for article in unique_articles:
        content_hash = ingestion._compute_content_hash(article.content)
        assert content_hash not in seen_hashes, "Duplicate content hash found in deduplicated list"
        seen_hashes.add(content_hash)
    
    # Verify we have fewer or equal articles after deduplication
    assert len(unique_articles) <= len(articles)
    
    # If we added a duplicate, verify it was removed
    if len(articles) > 1:
        assert len(unique_articles) < len(articles), "Duplicate was not removed"


@given(st.lists(st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), 
                        min_size=1, max_size=100), 
                min_size=2, max_size=10))
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_deduplication_with_identical_content(content_list):
    """
    Test that articles with identical content are deduplicated.
    """
    ingestion = DataIngestion()
    
    # Create articles where some have identical content
    articles = []
    for i, content in enumerate(content_list):
        article = Article(
            id=i,
            title=f"Title {i}",
            content=content,
            metadata={},
            raw_text=f"Title {i}\n\n{content}"
        )
        articles.append(article)
    
    # Add a duplicate of the first article with different title
    if len(articles) > 0:
        duplicate = Article(
            id=len(articles),
            title="Different Title",
            content=articles[0].content,  # Same content
            metadata={},
            raw_text=f"Different Title\n\n{articles[0].content}"
        )
        articles.append(duplicate)
    
    unique_articles = ingestion.remove_duplicates(articles)
    
    # Count unique content hashes in original
    original_hashes = set()
    for article in articles:
        original_hashes.add(ingestion._compute_content_hash(article.content))
    
    # Verify deduplicated list has exactly the number of unique content hashes
    assert len(unique_articles) == len(original_hashes)
    
    # Verify no duplicates in result
    result_hashes = set()
    for article in unique_articles:
        content_hash = ingestion._compute_content_hash(article.content)
        assert content_hash not in result_hashes
        result_hashes.add(content_hash)



# Property 4: Ingestion round-trip
# Feature: enhanced-ir-system, Property 4: Ingestion round-trip

@given(st.lists(article_dict_strategy(), min_size=1, max_size=5))
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_ingestion_roundtrip(articles_data):
    """
    **Feature: enhanced-ir-system, Property 4: Ingestion round-trip**
    **Validates: Requirements 1.5**
    
    For any set of articles, ingesting and then loading from storage 
    should produce equivalent article data.
    
    Note: This property applies to deduplicated articles, as the system
    is designed to work with unique content per Requirement 1.3.
    """
    ingestion = DataIngestion()
    
    # Create articles from data
    articles = []
    for i, data in enumerate(articles_data):
        article = Article(
            id=i,
            title=data.get('title', ''),
            content=data.get('content', ''),
            metadata={k: v for k, v in data.items() if k not in ['title', 'content']},
            raw_text=f"{data.get('title', '')}\n\n{data.get('content', '')}"
        )
        articles.append(article)
    
    # Deduplicate first (per Requirement 1.3, the system works with unique articles)
    original_articles = ingestion.remove_duplicates(articles)
    
    # Skip test if all articles were duplicates
    if len(original_articles) == 0:
        return
    
    # Save to temporary file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
        temp_path = f.name
    
    try:
        # Save articles
        ingestion.save_raw_data(original_articles, temp_path)
        
        # Load articles back (skip deduplication since we're loading saved data)
        loaded_articles = ingestion.load_articles(temp_path, format='json', skip_dedup=True)
        
        # Verify same number of articles
        assert len(loaded_articles) == len(original_articles), \
            f"Expected {len(original_articles)} articles, got {len(loaded_articles)}"
        
        # Verify each article's data is preserved
        for original, loaded in zip(original_articles, loaded_articles):
            assert loaded.title == original.title, \
                f"Title mismatch: expected '{original.title}', got '{loaded.title}'"
            assert loaded.content == original.content, \
                f"Content mismatch: expected '{original.content}', got '{loaded.content}'"
            assert loaded.raw_text == original.raw_text, \
                f"Raw text mismatch: expected '{original.raw_text}', got '{loaded.raw_text}'"
            
            # Verify metadata is preserved
            for key in original.metadata:
                assert key in loaded.metadata, f"Metadata key '{key}' missing in loaded article"
                assert loaded.metadata[key] == original.metadata[key], \
                    f"Metadata value mismatch for key '{key}'"
    
    finally:
        # Cleanup
        Path(temp_path).unlink(missing_ok=True)


@given(st.lists(article_dict_strategy(), min_size=1, max_size=5))
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_csv_json_roundtrip(articles_data):
    """
    Test that articles can be loaded from CSV, saved to JSON, and loaded back.
    """
    ingestion = DataIngestion()
    
    # Create temporary CSV file
    with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, 
                                     encoding='utf-8', newline='') as f:
        csv_path = f.name
        
        # Determine all possible fields
        all_fields = set(['title', 'content'])
        for data in articles_data:
            all_fields.update(data.keys())
        all_fields = sorted(list(all_fields))
        
        writer = csv.DictWriter(f, fieldnames=all_fields)
        writer.writeheader()
        for data in articles_data:
            row = {field: data.get(field, '') for field in all_fields}
            writer.writerow(row)
    
    json_path = None
    try:
        # Load from CSV
        articles_from_csv = ingestion.load_articles(csv_path, format='csv')
        
        # Save to JSON
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, 
                                         encoding='utf-8') as f:
            json_path = f.name
        
        ingestion.save_raw_data(articles_from_csv, json_path)
        
        # Load from JSON
        articles_from_json = ingestion.load_articles(json_path, format='json')
        
        # Verify same number of articles
        assert len(articles_from_json) == len(articles_from_csv)
        
        # Verify content is preserved
        for csv_article, json_article in zip(articles_from_csv, articles_from_json):
            assert json_article.title == csv_article.title
            assert json_article.content == csv_article.content
            assert json_article.raw_text == csv_article.raw_text
    
    finally:
        # Cleanup
        Path(csv_path).unlink(missing_ok=True)
        if json_path:
            Path(json_path).unlink(missing_ok=True)
