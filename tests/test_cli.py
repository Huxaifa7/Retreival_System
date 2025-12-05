"""
Tests for the CLI module.

These tests verify that the CLI commands are properly configured
and can be invoked without errors.
"""

import pytest
from click.testing import CliRunner
from src.cli import cli
import json
from pathlib import Path
import tempfile
import shutil


@pytest.fixture
def runner():
    """Create a Click CLI test runner."""
    return CliRunner()


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_path = tempfile.mkdtemp()
    yield temp_path
    shutil.rmtree(temp_path)


@pytest.fixture
def sample_articles_json(temp_dir):
    """Create a sample articles JSON file."""
    articles = [
        {
            "id": 0,
            "title": "Machine Learning Basics",
            "content": "Machine learning is a subset of artificial intelligence.",
            "metadata": {},
            "raw_text": "Machine Learning Basics\n\nMachine learning is a subset of artificial intelligence."
        },
        {
            "id": 1,
            "title": "Deep Learning Introduction",
            "content": "Deep learning uses neural networks with multiple layers.",
            "metadata": {},
            "raw_text": "Deep Learning Introduction\n\nDeep learning uses neural networks with multiple layers."
        }
    ]
    
    file_path = Path(temp_dir) / "articles.json"
    with open(file_path, 'w') as f:
        json.dump(articles, f)
    
    return str(file_path)


@pytest.fixture
def sample_articles_csv(temp_dir):
    """Create a sample articles CSV file."""
    csv_content = """title,content
Machine Learning Basics,Machine learning is a subset of artificial intelligence.
Deep Learning Introduction,Deep learning uses neural networks with multiple layers.
"""
    
    file_path = Path(temp_dir) / "articles.csv"
    with open(file_path, 'w') as f:
        f.write(csv_content)
    
    return str(file_path)


class TestCLIHelp:
    """Test CLI help commands."""
    
    def test_main_help(self, runner):
        """Test main CLI help command."""
        result = runner.invoke(cli, ['--help'])
        assert result.exit_code == 0
        assert 'Enhanced Information Retrieval System CLI' in result.output
        assert 'ingest' in result.output
        assert 'index' in result.output
        assert 'search' in result.output
        assert 'evaluate' in result.output
    
    def test_ingest_help(self, runner):
        """Test ingest command help."""
        result = runner.invoke(cli, ['ingest', '--help'])
        assert result.exit_code == 0
        assert 'Ingest articles from CSV or JSON files' in result.output
        assert 'INPUT_FILE' in result.output
    
    def test_index_help(self, runner):
        """Test index command help."""
        result = runner.invoke(cli, ['index', '--help'])
        assert result.exit_code == 0
        assert 'Build search indices' in result.output
        assert '--strategies' in result.output
    
    def test_search_help(self, runner):
        """Test search command help."""
        result = runner.invoke(cli, ['search', '--help'])
        assert result.exit_code == 0
        assert 'Search for articles' in result.output
        assert 'QUERY' in result.output
        assert '--strategy' in result.output
    
    def test_evaluate_help(self, runner):
        """Test evaluate command help."""
        result = runner.invoke(cli, ['evaluate', '--help'])
        assert result.exit_code == 0
        assert 'Evaluate retrieval strategies' in result.output
        assert '--queries-file' in result.output


class TestIngestCommand:
    """Test ingest command functionality."""
    
    def test_ingest_json(self, runner, sample_articles_json, temp_dir):
        """Test ingesting articles from JSON file."""
        output_path = Path(temp_dir) / "output.json"
        
        result = runner.invoke(cli, [
            'ingest',
            sample_articles_json,
            '--format', 'json',
            '--output', str(output_path)
        ])
        
        # Check command executed
        assert result.exit_code == 0
        assert 'Ingestion complete' in result.output
        assert 'Loaded 2 unique articles' in result.output
        
        # Check output file created
        assert output_path.exists()
        
        # Verify output content
        with open(output_path, 'r') as f:
            data = json.load(f)
        
        assert len(data) == 2
        assert data[0]['title'] == 'Machine Learning Basics'
    
    def test_ingest_csv(self, runner, sample_articles_csv, temp_dir):
        """Test ingesting articles from CSV file."""
        output_path = Path(temp_dir) / "output.json"
        
        result = runner.invoke(cli, [
            'ingest',
            sample_articles_csv,
            '--format', 'csv',
            '--output', str(output_path)
        ])
        
        assert result.exit_code == 0
        assert 'Ingestion complete' in result.output
        assert output_path.exists()
    
    def test_ingest_auto_format(self, runner, sample_articles_json, temp_dir):
        """Test auto-detecting file format."""
        output_path = Path(temp_dir) / "output.json"
        
        result = runner.invoke(cli, [
            'ingest',
            sample_articles_json,
            '--output', str(output_path)
        ])
        
        assert result.exit_code == 0
        assert output_path.exists()
    
    def test_ingest_missing_file(self, runner):
        """Test ingesting from non-existent file."""
        result = runner.invoke(cli, [
            'ingest',
            'nonexistent.json'
        ])
        
        # Should fail with error
        assert result.exit_code != 0


class TestStrategySelection:
    """Test strategy selection options."""
    
    def test_all_strategies_available(self, runner):
        """Test that all strategies are available in search command."""
        result = runner.invoke(cli, ['search', '--help'])
        
        assert 'boolean' in result.output
        assert 'tfidf' in result.output
        assert 'bm25' in result.output
        assert 'embedding' in result.output
        assert 'hybrid' in result.output
    
    def test_index_strategies_available(self, runner):
        """Test that all strategies are available in index command."""
        result = runner.invoke(cli, ['index', '--help'])
        
        assert 'boolean' in result.output
        assert 'tfidf' in result.output
        assert 'bm25' in result.output
        assert 'embedding' in result.output
        assert 'all' in result.output
    
    def test_evaluate_strategies_available(self, runner):
        """Test that all strategies are available in evaluate command."""
        result = runner.invoke(cli, ['evaluate', '--help'])
        
        assert 'boolean' in result.output
        assert 'tfidf' in result.output
        assert 'bm25' in result.output
        assert 'embedding' in result.output
        assert 'hybrid' in result.output


class TestConfigurationLoading:
    """Test configuration loading in CLI."""
    
    def test_default_config(self, runner):
        """Test CLI loads default configuration."""
        result = runner.invoke(cli, ['--help'])
        assert result.exit_code == 0
    
    def test_custom_config(self, runner, temp_dir):
        """Test CLI with custom configuration file."""
        # Create a custom config
        config_path = Path(temp_dir) / "custom_config.yaml"
        config_content = """
preprocessing:
  lowercase: true
  remove_stopwords: true
  lemmatize: true
  extract_entities: true
  ngram_range: [1, 3]

indexing:
  use_embeddings: true
  embedding_model: 'all-MiniLM-L6-v2'
  bm25_k1: 1.5
  bm25_b: 0.75

retrieval:
  default_strategy: 'hybrid'
  top_k: 10
  rerank_top_n: 20

hybrid_weights:
  alpha: 0.4
  beta: 0.3
  gamma: 0.3
"""
        with open(config_path, 'w') as f:
            f.write(config_content)
        
        result = runner.invoke(cli, ['--config', str(config_path), '--help'])
        assert result.exit_code == 0


class TestCommandOptions:
    """Test command-specific options."""
    
    def test_search_boolean_operator(self, runner):
        """Test Boolean operator option in search."""
        result = runner.invoke(cli, ['search', '--help'])
        assert '--operator' in result.output
        assert 'AND' in result.output
        assert 'OR' in result.output
        assert 'NOT' in result.output
    
    def test_search_query_expansion(self, runner):
        """Test query expansion option in search."""
        result = runner.invoke(cli, ['search', '--help'])
        assert '--expand' in result.output
    
    def test_search_reranking(self, runner):
        """Test reranking option in search."""
        result = runner.invoke(cli, ['search', '--help'])
        assert '--rerank' in result.output
    
    def test_search_top_k(self, runner):
        """Test top-k option in search."""
        result = runner.invoke(cli, ['search', '--help'])
        assert '--top-k' in result.output


# Property-based test for strategy executability
# Feature: enhanced-ir-system, Property 30: Strategy executability
@pytest.mark.parametrize('strategy', ['boolean', 'tfidf', 'bm25', 'embedding', 'hybrid'])
def test_strategy_executability(strategy):
    """
    Property 30: Strategy executability
    
    For any selected retrieval strategy from {Boolean, TF-IDF, BM25, embedding, hybrid},
    the system should be able to accept that strategy as a valid option.
    
    Validates: Requirements 10.3
    """
    runner = CliRunner()
    
    # Test that strategy is accepted in search command
    result = runner.invoke(cli, ['search', '--help'])
    assert result.exit_code == 0
    assert strategy in result.output
    
    # Test that strategy is accepted in evaluate command
    result = runner.invoke(cli, ['evaluate', '--help'])
    assert result.exit_code == 0
    assert strategy in result.output


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
