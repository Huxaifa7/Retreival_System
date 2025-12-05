"""
Tests for the Evaluator module.

Tests cover all evaluation metrics including precision, recall, nDCG, MAP,
query timing, and memory measurement.
"""

import pytest
import numpy as np
import time
from pathlib import Path
import shutil
from src.evaluator import Evaluator


class TestPrecisionAtK:
    """Tests for precision_at_k metric."""
    
    def test_perfect_precision(self):
        """Test precision when all retrieved docs are relevant."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3, 4, 5}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 5)
        assert precision == 1.0
    
    def test_zero_precision(self):
        """Test precision when no retrieved docs are relevant."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {6, 7, 8, 9, 10}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 5)
        assert precision == 0.0
    
    def test_partial_precision(self):
        """Test precision with some relevant docs."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 5)
        assert precision == 0.6  # 3 out of 5
    
    def test_precision_at_k_smaller_than_retrieved(self):
        """Test precision when k is smaller than retrieved list."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 3)
        assert precision == pytest.approx(2/3)  # 2 out of 3
    
    def test_precision_with_zero_k(self):
        """Test precision with k=0."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3]
        relevant = {1, 2, 3}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 0)
        assert precision == 0.0
    
    def test_precision_with_empty_retrieved(self):
        """Test precision with empty retrieved list."""
        evaluator = Evaluator()
        retrieved = []
        relevant = {1, 2, 3}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 5)
        assert precision == 0.0


class TestRecallAtK:
    """Tests for recall_at_k metric."""
    
    def test_perfect_recall(self):
        """Test recall when all relevant docs are retrieved."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3}
        
        recall = evaluator.recall_at_k(retrieved, relevant, 5)
        assert recall == 1.0
    
    def test_zero_recall(self):
        """Test recall when no relevant docs are retrieved."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {6, 7, 8}
        
        recall = evaluator.recall_at_k(retrieved, relevant, 5)
        assert recall == 0.0
    
    def test_partial_recall(self):
        """Test recall with some relevant docs retrieved."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5, 7, 9}
        
        recall = evaluator.recall_at_k(retrieved, relevant, 5)
        assert recall == 0.6  # 3 out of 5 relevant docs
    
    def test_recall_at_k_smaller_than_relevant(self):
        """Test recall when k is smaller than number of relevant docs."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5, 7, 9}
        
        recall = evaluator.recall_at_k(retrieved, relevant, 3)
        assert recall == 0.4  # 2 out of 5 relevant docs
    
    def test_recall_with_empty_relevant(self):
        """Test recall with no relevant documents."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3]
        relevant = set()
        
        recall = evaluator.recall_at_k(retrieved, relevant, 5)
        assert recall == 0.0
    
    def test_recall_with_zero_k(self):
        """Test recall with k=0."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3]
        relevant = {1, 2, 3}
        
        recall = evaluator.recall_at_k(retrieved, relevant, 0)
        assert recall == 0.0


class TestNDCGAtK:
    """Tests for ndcg_at_k metric."""
    
    def test_perfect_ndcg(self):
        """Test nDCG with perfect ranking."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevance_scores = {1: 3, 2: 2, 3: 1, 4: 0, 5: 0}
        
        ndcg = evaluator.ndcg_at_k(retrieved, relevance_scores, 5)
        assert ndcg == pytest.approx(1.0, abs=0.01)
    
    def test_worst_ndcg(self):
        """Test nDCG with worst possible ranking."""
        evaluator = Evaluator()
        retrieved = [5, 4, 3, 2, 1]
        relevance_scores = {1: 3, 2: 2, 3: 1, 4: 0, 5: 0}
        
        ndcg = evaluator.ndcg_at_k(retrieved, relevance_scores, 5)
        assert ndcg < 1.0
    
    def test_ndcg_with_binary_relevance(self):
        """Test nDCG with binary relevance (0 or 1)."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevance_scores = {1: 1, 2: 1, 3: 0, 4: 0, 5: 0}
        
        ndcg = evaluator.ndcg_at_k(retrieved, relevance_scores, 5)
        assert 0.0 <= ndcg <= 1.0
    
    def test_ndcg_with_all_zero_relevance(self):
        """Test nDCG when all documents have zero relevance."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3]
        relevance_scores = {1: 0, 2: 0, 3: 0}
        
        ndcg = evaluator.ndcg_at_k(retrieved, relevance_scores, 3)
        assert ndcg == 0.0
    
    def test_ndcg_at_k_smaller_than_retrieved(self):
        """Test nDCG when k is smaller than retrieved list."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevance_scores = {1: 3, 2: 2, 3: 1, 4: 0, 5: 0}
        
        ndcg = evaluator.ndcg_at_k(retrieved, relevance_scores, 3)
        assert 0.0 <= ndcg <= 1.0
    
    def test_ndcg_with_zero_k(self):
        """Test nDCG with k=0."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3]
        relevance_scores = {1: 3, 2: 2, 3: 1}
        
        ndcg = evaluator.ndcg_at_k(retrieved, relevance_scores, 0)
        assert ndcg == 0.0


class TestMeanAveragePrecision:
    """Tests for mean_average_precision metric."""
    
    def test_perfect_map(self):
        """Test MAP with perfect rankings for all queries."""
        evaluator = Evaluator()
        results = [[1, 2, 3], [4, 5, 6]]
        relevant_sets = [{1, 2, 3}, {4, 5, 6}]
        
        map_score = evaluator.mean_average_precision(results, relevant_sets)
        assert map_score == 1.0
    
    def test_zero_map(self):
        """Test MAP when no relevant docs are retrieved."""
        evaluator = Evaluator()
        results = [[1, 2, 3], [4, 5, 6]]
        relevant_sets = [{7, 8, 9}, {10, 11, 12}]
        
        map_score = evaluator.mean_average_precision(results, relevant_sets)
        assert map_score == 0.0
    
    def test_partial_map(self):
        """Test MAP with some relevant docs retrieved."""
        evaluator = Evaluator()
        results = [[1, 2, 3], [4, 5, 6]]
        relevant_sets = [{1, 3}, {4, 6}]
        
        map_score = evaluator.mean_average_precision(results, relevant_sets)
        assert 0.0 < map_score < 1.0
    
    def test_map_with_empty_results(self):
        """Test MAP with empty results."""
        evaluator = Evaluator()
        results = []
        relevant_sets = []
        
        map_score = evaluator.mean_average_precision(results, relevant_sets)
        assert map_score == 0.0
    
    def test_map_with_mismatched_lengths(self):
        """Test MAP raises error with mismatched input lengths."""
        evaluator = Evaluator()
        results = [[1, 2, 3]]
        relevant_sets = [{1, 2}, {3, 4}]
        
        with pytest.raises(ValueError):
            evaluator.mean_average_precision(results, relevant_sets)
    
    def test_map_with_empty_relevant_set(self):
        """Test MAP when some queries have no relevant docs."""
        evaluator = Evaluator()
        results = [[1, 2, 3], [4, 5, 6]]
        relevant_sets = [{1, 2}, set()]
        
        map_score = evaluator.mean_average_precision(results, relevant_sets)
        # Should only consider queries with relevant docs
        assert 0.0 < map_score <= 1.0


class TestQueryTiming:
    """Tests for measure_query_time."""
    
    def test_query_time_positive(self):
        """Test that query time is positive."""
        evaluator = Evaluator()
        
        def dummy_search(query):
            time.sleep(0.001)  # Sleep for 1ms
            return [1, 2, 3]
        
        elapsed = evaluator.measure_query_time(dummy_search, "test query")
        assert elapsed > 0.0
    
    def test_query_time_in_milliseconds(self):
        """Test that query time is measured in milliseconds."""
        evaluator = Evaluator()
        
        def dummy_search(query):
            time.sleep(0.01)  # Sleep for 10ms
            return [1, 2, 3]
        
        elapsed = evaluator.measure_query_time(dummy_search, "test query")
        # Should be around 10ms (with some tolerance)
        assert 5.0 < elapsed < 50.0
    
    def test_query_time_with_fast_function(self):
        """Test query time with very fast function."""
        evaluator = Evaluator()
        
        def fast_search(query):
            return [1, 2, 3]
        
        elapsed = evaluator.measure_query_time(fast_search, "test query")
        assert elapsed >= 0.0


class TestIndexSize:
    """Tests for measure_index_size."""
    
    def test_index_size_positive(self):
        """Test that index size is positive."""
        evaluator = Evaluator()
        index = {"term1": [1, 2, 3], "term2": [4, 5]}
        
        size = evaluator.measure_index_size(index)
        assert size > 0
    
    def test_larger_index_has_larger_size(self):
        """Test that larger indices have larger sizes."""
        evaluator = Evaluator()
        small_index = {"term1": [1]}
        large_index = {"term" + str(i): list(range(100)) for i in range(100)}
        
        small_size = evaluator.measure_index_size(small_index)
        large_size = evaluator.measure_index_size(large_index)
        
        assert large_size > small_size
    
    def test_index_size_with_different_types(self):
        """Test index size measurement with different object types."""
        evaluator = Evaluator()
        
        dict_index = {"a": 1, "b": 2}
        list_index = [1, 2, 3, 4, 5]
        
        dict_size = evaluator.measure_index_size(dict_index)
        list_size = evaluator.measure_index_size(list_index)
        
        assert dict_size > 0
        assert list_size > 0


class TestReportGeneration:
    """Tests for generate_report."""
    
    @pytest.fixture
    def test_output_dir(self, tmp_path):
        """Create temporary output directory."""
        output_dir = tmp_path / "test_results"
        yield str(output_dir)
        # Cleanup
        if output_dir.exists():
            shutil.rmtree(output_dir)
    
    def test_generate_report_creates_files(self, test_output_dir):
        """Test that report generation creates expected files."""
        evaluator = Evaluator()
        metrics = {
            'strategies': ['BM25', 'TF-IDF'],
            'precision_at_10': [0.8, 0.7],
            'recall_at_10': [0.6, 0.5],
            'ndcg_at_10': [0.85, 0.75],
            'map': [0.78, 0.68],
            'query_time_ms': [15.2, 12.5]
        }
        
        evaluator.generate_report(metrics, test_output_dir)
        
        output_path = Path(test_output_dir)
        assert output_path.exists()
        assert (output_path / "evaluation_summary.csv").exists()
    
    def test_generate_report_with_empty_metrics(self, test_output_dir):
        """Test report generation with empty metrics."""
        evaluator = Evaluator()
        metrics = {}
        
        # Should not raise error
        evaluator.generate_report(metrics, test_output_dir)
    
    def test_generate_report_creates_charts(self, test_output_dir):
        """Test that report generation creates chart files."""
        evaluator = Evaluator()
        metrics = {
            'strategies': ['BM25', 'TF-IDF', 'Embedding'],
            'precision_at_10': [0.8, 0.7, 0.75],
            'recall_at_10': [0.6, 0.5, 0.55],
            'ndcg_at_10': [0.85, 0.75, 0.80],
            'map': [0.78, 0.68, 0.73],
            'query_time_ms': [15.2, 12.5, 20.1]
        }
        
        evaluator.generate_report(metrics, test_output_dir)
        
        output_path = Path(test_output_dir)
        # Check for chart files
        assert (output_path / "precision_recall_comparison.png").exists()
        assert (output_path / "ranking_quality_comparison.png").exists()
        assert (output_path / "query_time_comparison.png").exists()


class TestEdgeCases:
    """Tests for edge cases and error handling."""
    
    def test_metrics_with_single_document(self):
        """Test metrics with single document."""
        evaluator = Evaluator()
        retrieved = [1]
        relevant = {1}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 1)
        recall = evaluator.recall_at_k(retrieved, relevant, 1)
        
        assert precision == 1.0
        assert recall == 1.0
    
    def test_metrics_with_large_k(self):
        """Test metrics when k is larger than retrieved list."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3]
        relevant = {1, 2, 3}
        
        precision = evaluator.precision_at_k(retrieved, relevant, 100)
        # Should only consider available documents
        assert precision == 1.0
    
    def test_ndcg_with_missing_relevance_scores(self):
        """Test nDCG when some documents have no relevance scores."""
        evaluator = Evaluator()
        retrieved = [1, 2, 3, 4, 5]
        relevance_scores = {1: 3, 2: 2}  # Missing scores for 3, 4, 5
        
        ndcg = evaluator.ndcg_at_k(retrieved, relevance_scores, 5)
        assert 0.0 <= ndcg <= 1.0
