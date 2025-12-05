"""
Integration tests for the IR Pipeline.

Tests the complete end-to-end pipeline from data ingestion through retrieval.
"""

import pytest
import tempfile
import json
from pathlib import Path
from src.ir_pipeline import IRPipeline


@pytest.fixture
def sample_articles_file():
    """Create a temporary JSON file with sample articles."""
    articles = [
        {
            "title": "Python Programming",
            "content": "Python is a high-level programming language known for its simplicity and readability."
        },
        {
            "title": "Machine Learning Basics",
            "content": "Machine learning is a subset of artificial intelligence that enables systems to learn from data."
        },
        {
            "title": "Data Science Introduction",
            "content": "Data science combines statistics, programming, and domain knowledge to extract insights from data."
        },
        {
            "title": "Web Development with Python",
            "content": "Python is widely used for web development with frameworks like Django and Flask."
        },
        {
            "title": "Natural Language Processing",
            "content": "Natural language processing enables computers to understand and process human language."
        }
    ]
    
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(articles, f)
        return f.name


@pytest.fixture
def pipeline():
    """Create a pipeline instance with default configuration."""
    return IRPipeline()


def test_pipeline_initialization(pipeline):
    """Test that pipeline initializes successfully."""
    pipeline.initialize()
    
    assert pipeline.is_initialized
    assert pipeline.data_ingestion is not None
    assert pipeline.preprocessor is not None
    assert pipeline.boolean_index is not None
    assert pipeline.tfidf_index is not None
    assert pipeline.bm25_index is not None
    assert pipeline.query_processor is not None
    assert pipeline.retrieval_engine is not None
    assert pipeline.hybrid_ranker is not None


def test_data_ingestion(pipeline, sample_articles_file):
    """Test data ingestion from file."""
    pipeline.initialize()
    
    num_articles = pipeline.ingest_data(sample_articles_file, format='json')
    
    assert num_articles == 5
    assert len(pipeline.articles) == 5
    assert all(article.title for article in pipeline.articles)
    assert all(article.content for article in pipeline.articles)


def test_document_preprocessing(pipeline, sample_articles_file):
    """Test document preprocessing."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    
    num_processed = pipeline.preprocess_documents()
    
    assert num_processed == 5
    assert len(pipeline.processed_documents) == 5
    
    # Check that documents are properly preprocessed
    for doc in pipeline.processed_documents.values():
        assert len(doc.tokens) > 0
        assert len(doc.lemmas) > 0
        assert doc.original is not None


def test_index_building(pipeline, sample_articles_file):
    """Test building all indices."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    
    results = pipeline.build_indices()
    
    assert results['boolean'] is True
    assert results['tfidf'] is True
    assert results['bm25'] is True
    # Embedding may be False if model not available
    
    assert pipeline.is_indexed


def test_boolean_search(pipeline, sample_articles_file):
    """Test Boolean search functionality."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    results = pipeline.search("python programming", strategy='boolean', k=10)
    
    assert len(results) > 0
    assert all(hasattr(r, 'doc_id') for r in results)
    assert all(hasattr(r, 'score') for r in results)
    assert all(hasattr(r, 'title') for r in results)
    assert all(hasattr(r, 'snippet') for r in results)


def test_tfidf_search(pipeline, sample_articles_file):
    """Test TF-IDF search functionality."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    results = pipeline.search("machine learning", strategy='tfidf', k=10)
    
    assert len(results) > 0
    # Results should be ranked by score
    if len(results) > 1:
        assert results[0].score >= results[1].score


def test_bm25_search(pipeline, sample_articles_file):
    """Test BM25 search functionality."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    results = pipeline.search("data science", strategy='bm25', k=10)
    
    assert len(results) > 0
    # Results should be ranked by score
    if len(results) > 1:
        assert results[0].score >= results[1].score


def test_hybrid_search(pipeline, sample_articles_file):
    """Test hybrid search combining multiple strategies."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    results = pipeline.search("python web development", strategy='hybrid', k=10)
    
    assert len(results) > 0
    # Results should be ranked by combined score
    if len(results) > 1:
        assert results[0].score >= results[1].score


def test_query_expansion(pipeline, sample_articles_file):
    """Test search with query expansion enabled."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    # Search with and without expansion
    results_no_expansion = pipeline.search("programming", strategy='bm25', k=10, enable_expansion=False)
    results_with_expansion = pipeline.search("programming", strategy='bm25', k=10, enable_expansion=True)
    
    # Both should return results
    assert len(results_no_expansion) > 0
    assert len(results_with_expansion) > 0


def test_empty_query(pipeline, sample_articles_file):
    """Test handling of empty query."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    # Empty query should return empty results or handle gracefully
    results = pipeline.search("", strategy='bm25', k=10)
    assert isinstance(results, list)


def test_pipeline_statistics(pipeline, sample_articles_file):
    """Test getting pipeline statistics."""
    pipeline.initialize()
    
    stats = pipeline.get_statistics()
    assert stats['initialized'] is True
    assert stats['indexed'] is False
    
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    stats = pipeline.get_statistics()
    assert stats['initialized'] is True
    assert stats['indexed'] is True
    assert stats['num_articles'] == 5
    assert stats['num_processed_documents'] == 5


def test_index_persistence(pipeline, sample_articles_file):
    """Test saving and loading indices."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    # Save indices
    with tempfile.TemporaryDirectory() as tmpdir:
        pipeline.save_indices(tmpdir)
        
        # Create new pipeline and load indices
        new_pipeline = IRPipeline()
        new_pipeline.initialize()
        new_pipeline.load_indices(tmpdir)
        
        assert new_pipeline.is_indexed
        
        # Test that loaded pipeline can search
        results = new_pipeline.search("python", strategy='bm25', k=10)
        assert len(results) > 0


def test_error_handling_no_initialization(pipeline):
    """Test error handling when pipeline not initialized."""
    with pytest.raises(RuntimeError, match="not initialized"):
        pipeline.ingest_data("dummy.json")


def test_error_handling_no_data(pipeline):
    """Test error handling when no data ingested."""
    pipeline.initialize()
    
    with pytest.raises(RuntimeError, match="No articles"):
        pipeline.preprocess_documents()


def test_error_handling_no_preprocessing(pipeline, sample_articles_file):
    """Test error handling when documents not preprocessed."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    
    with pytest.raises(RuntimeError, match="No preprocessed documents"):
        pipeline.build_indices()


def test_error_handling_no_indices(pipeline, sample_articles_file):
    """Test error handling when indices not built."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    
    with pytest.raises(RuntimeError, match="not built"):
        pipeline.search("test query", strategy='bm25')


def test_error_handling_invalid_strategy(pipeline, sample_articles_file):
    """Test error handling for invalid search strategy."""
    pipeline.initialize()
    pipeline.ingest_data(sample_articles_file, format='json')
    pipeline.preprocess_documents()
    pipeline.build_indices()
    
    with pytest.raises(ValueError, match="Invalid strategy"):
        pipeline.search("test query", strategy='invalid_strategy')


def test_complete_pipeline_workflow(pipeline, sample_articles_file):
    """Test complete end-to-end pipeline workflow."""
    # Initialize
    pipeline.initialize()
    assert pipeline.is_initialized
    
    # Ingest data
    num_articles = pipeline.ingest_data(sample_articles_file, format='json')
    assert num_articles == 5
    
    # Preprocess
    num_processed = pipeline.preprocess_documents()
    assert num_processed == 5
    
    # Build indices
    results = pipeline.build_indices()
    assert all(results.values())
    
    # Search with different strategies
    for strategy in ['boolean', 'tfidf', 'bm25', 'hybrid']:
        results = pipeline.search("python programming", strategy=strategy, k=5)
        assert len(results) > 0
        assert all(isinstance(r.score, (int, float)) for r in results)
    
    # Get statistics
    stats = pipeline.get_statistics()
    assert stats['initialized']
    assert stats['indexed']
    assert stats['num_articles'] == 5
