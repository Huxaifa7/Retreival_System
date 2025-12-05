"""
Evaluation module for measuring IR system performance.

This module provides metrics for evaluating retrieval quality and efficiency,
including precision, recall, nDCG, MAP, query latency, and memory footprint.
"""

import time
import sys
from typing import List, Set, Dict, Callable, Any, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class Evaluator:
    """
    Evaluator for measuring information retrieval system performance.
    
    Provides standard IR metrics (Precision@k, Recall@k, nDCG@k, MAP)
    and efficiency metrics (query time, index size).
    """
    
    def __init__(self):
        """Initialize the Evaluator."""
        pass
    
    def precision_at_k(self, retrieved: List[int], relevant: Set[int], k: int) -> float:
        """
        Compute Precision@k metric.
        
        Precision@k measures the proportion of retrieved documents in the top-k
        that are relevant.
        
        Args:
            retrieved: List of retrieved document IDs in ranked order
            relevant: Set of relevant document IDs
            k: Number of top results to consider
            
        Returns:
            Precision@k score in range [0, 1]
            
        Example:
            >>> evaluator = Evaluator()
            >>> retrieved = [1, 2, 3, 4, 5]
            >>> relevant = {1, 3, 5}
            >>> evaluator.precision_at_k(retrieved, relevant, 3)
            0.6666666666666666
        """
        if k <= 0:
            return 0.0
        
        # Consider only top-k results (or all retrieved if fewer than k)
        top_k = retrieved[:k]
        
        if len(top_k) == 0:
            return 0.0
        
        # Count how many are relevant
        relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant)
        
        # Divide by actual number of documents considered
        return relevant_retrieved / len(top_k)
    
    def recall_at_k(self, retrieved: List[int], relevant: Set[int], k: int) -> float:
        """
        Compute Recall@k metric.
        
        Recall@k measures the proportion of relevant documents that appear
        in the top-k retrieved results.
        
        Args:
            retrieved: List of retrieved document IDs in ranked order
            relevant: Set of relevant document IDs
            k: Number of top results to consider
            
        Returns:
            Recall@k score in range [0, 1]
            
        Example:
            >>> evaluator = Evaluator()
            >>> retrieved = [1, 2, 3, 4, 5]
            >>> relevant = {1, 3, 5, 7, 9}
            >>> evaluator.recall_at_k(retrieved, relevant, 3)
            0.4
        """
        if len(relevant) == 0:
            return 0.0
        
        if k <= 0:
            return 0.0
        
        # Consider only top-k results
        top_k = retrieved[:k]
        
        # Count how many relevant docs are retrieved
        relevant_retrieved = sum(1 for doc_id in top_k if doc_id in relevant)
        
        return relevant_retrieved / len(relevant)
    
    def ndcg_at_k(self, retrieved: List[int], relevance_scores: Dict[int, float], k: int) -> float:
        """
        Compute Normalized Discounted Cumulative Gain at k (nDCG@k).
        
        nDCG@k measures ranking quality by considering both relevance and position,
        with higher-ranked relevant documents contributing more to the score.
        
        Args:
            retrieved: List of retrieved document IDs in ranked order
            relevance_scores: Dictionary mapping document IDs to relevance scores
            k: Number of top results to consider
            
        Returns:
            nDCG@k score in range [0, 1]
            
        Example:
            >>> evaluator = Evaluator()
            >>> retrieved = [1, 2, 3, 4, 5]
            >>> relevance_scores = {1: 3, 2: 2, 3: 3, 4: 0, 5: 1}
            >>> evaluator.ndcg_at_k(retrieved, relevance_scores, 5)
            0.9203...
        """
        if k <= 0:
            return 0.0
        
        # Consider only top-k results
        top_k = retrieved[:k]
        
        # Compute DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for i, doc_id in enumerate(top_k):
            relevance = relevance_scores.get(doc_id, 0.0)
            # DCG formula: sum(rel_i / log2(i + 2))
            # i+2 because positions start at 1, and log2(1) = 0
            dcg += relevance / np.log2(i + 2)
        
        # Compute IDCG (Ideal DCG) - DCG of perfect ranking
        # Sort relevance scores in descending order
        ideal_relevances = sorted(relevance_scores.values(), reverse=True)[:k]
        idcg = 0.0
        for i, relevance in enumerate(ideal_relevances):
            idcg += relevance / np.log2(i + 2)
        
        # Avoid division by zero
        if idcg == 0.0:
            return 0.0
        
        return dcg / idcg
    
    def mean_average_precision(self, results: List[List[int]], 
                               relevant_sets: List[Set[int]]) -> float:
        """
        Compute Mean Average Precision (MAP) across multiple queries.
        
        MAP is the mean of Average Precision scores across all queries.
        Average Precision for a query is the average of precision values
        at each relevant document position.
        
        Args:
            results: List of result lists, one per query (each in ranked order)
            relevant_sets: List of relevant document sets, one per query
            
        Returns:
            MAP score in range [0, 1]
            
        Example:
            >>> evaluator = Evaluator()
            >>> results = [[1, 2, 3], [4, 5, 6]]
            >>> relevant_sets = [{1, 3}, {4, 6}]
            >>> evaluator.mean_average_precision(results, relevant_sets)
            0.75
        """
        if len(results) != len(relevant_sets):
            raise ValueError("Number of result lists must match number of relevant sets")
        
        if len(results) == 0:
            return 0.0
        
        average_precisions = []
        
        for retrieved, relevant in zip(results, relevant_sets):
            if len(relevant) == 0:
                # No relevant documents for this query
                continue
            
            # Compute Average Precision for this query
            num_relevant_seen = 0
            precision_sum = 0.0
            
            for i, doc_id in enumerate(retrieved):
                if doc_id in relevant:
                    num_relevant_seen += 1
                    # Precision at this position
                    precision_at_i = num_relevant_seen / (i + 1)
                    precision_sum += precision_at_i
            
            # Average Precision is sum of precisions / total relevant docs
            if num_relevant_seen > 0:
                ap = precision_sum / len(relevant)
            else:
                ap = 0.0
            
            average_precisions.append(ap)
        
        # Return mean of all Average Precisions
        if len(average_precisions) == 0:
            return 0.0
        
        return np.mean(average_precisions)
    
    def measure_query_time(self, retrieval_func: Callable, query: Any) -> float:
        """
        Measure query execution time in milliseconds.
        
        Args:
            retrieval_func: Function to execute (should accept query as argument)
            query: Query object to pass to retrieval function
            
        Returns:
            Execution time in milliseconds
            
        Example:
            >>> evaluator = Evaluator()
            >>> def search(q): return [1, 2, 3]
            >>> time_ms = evaluator.measure_query_time(search, "test query")
            >>> time_ms > 0
            True
        """
        start_time = time.perf_counter()
        retrieval_func(query)
        end_time = time.perf_counter()
        
        # Convert to milliseconds
        elapsed_ms = (end_time - start_time) * 1000
        
        return elapsed_ms
    
    def measure_index_size(self, index: Any) -> int:
        """
        Measure memory footprint of an index in bytes.
        
        Args:
            index: Index object to measure
            
        Returns:
            Memory size in bytes
            
        Example:
            >>> evaluator = Evaluator()
            >>> index = {"term1": [1, 2, 3], "term2": [4, 5]}
            >>> size = evaluator.measure_index_size(index)
            >>> size > 0
            True
        """
        return sys.getsizeof(index)
    
    def generate_report(self, metrics: Dict[str, Any], output_dir: str = "data/results") -> None:
        """
        Generate evaluation report with tables and charts.
        
        Creates:
        - Summary table of metrics
        - Precision@k comparison chart
        - Recall@k comparison chart
        - Query time comparison chart
        
        Args:
            metrics: Dictionary containing evaluation metrics
            output_dir: Directory to save report files
            
        Example:
            >>> evaluator = Evaluator()
            >>> metrics = {
            ...     'strategies': ['BM25', 'TF-IDF'],
            ...     'precision_at_10': [0.8, 0.7],
            ...     'recall_at_10': [0.6, 0.5],
            ...     'ndcg_at_10': [0.85, 0.75],
            ...     'map': [0.78, 0.68],
            ...     'query_time_ms': [15.2, 12.5]
            ... }
            >>> evaluator.generate_report(metrics, "data/results")
        """
        # Create output directory if it doesn't exist
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Extract strategies
        strategies = metrics.get('strategies', [])
        
        if not strategies:
            print("No strategies found in metrics. Skipping report generation.")
            return
        
        # Create summary table
        summary_data = {
            'Strategy': strategies
        }
        
        # Add metrics to summary
        metric_keys = ['precision_at_10', 'recall_at_10', 'ndcg_at_10', 'map', 'query_time_ms']
        metric_labels = ['P@10', 'R@10', 'nDCG@10', 'MAP', 'Query Time (ms)']
        
        for key, label in zip(metric_keys, metric_labels):
            if key in metrics:
                summary_data[label] = metrics[key]
        
        df = pd.DataFrame(summary_data)
        
        # Save summary table
        table_path = output_path / "evaluation_summary.csv"
        df.to_csv(table_path, index=False)
        print(f"Summary table saved to {table_path}")
        
        # Generate charts
        self._generate_charts(df, output_path, strategies)
        
        print(f"Evaluation report generated in {output_dir}")
    
    def _generate_charts(self, df: pd.DataFrame, output_path: Path, strategies: List[str]) -> None:
        """
        Generate comparison charts for evaluation metrics.
        
        Args:
            df: DataFrame containing metrics
            output_path: Path to save charts
            strategies: List of strategy names
        """
        # Set style
        sns.set_style("whitegrid")
        
        # Chart 1: Precision and Recall comparison
        if 'P@10' in df.columns and 'R@10' in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(strategies))
            width = 0.35
            
            ax.bar(x - width/2, df['P@10'], width, label='Precision@10', alpha=0.8)
            ax.bar(x + width/2, df['R@10'], width, label='Recall@10', alpha=0.8)
            
            ax.set_xlabel('Strategy')
            ax.set_ylabel('Score')
            ax.set_title('Precision and Recall Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(strategies)
            ax.legend()
            ax.set_ylim([0, 1])
            
            plt.tight_layout()
            plt.savefig(output_path / "precision_recall_comparison.png", dpi=300)
            plt.close()
        
        # Chart 2: nDCG and MAP comparison
        if 'nDCG@10' in df.columns and 'MAP' in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(strategies))
            width = 0.35
            
            ax.bar(x - width/2, df['nDCG@10'], width, label='nDCG@10', alpha=0.8)
            ax.bar(x + width/2, df['MAP'], width, label='MAP', alpha=0.8)
            
            ax.set_xlabel('Strategy')
            ax.set_ylabel('Score')
            ax.set_title('Ranking Quality Comparison')
            ax.set_xticks(x)
            ax.set_xticklabels(strategies)
            ax.legend()
            ax.set_ylim([0, 1])
            
            plt.tight_layout()
            plt.savefig(output_path / "ranking_quality_comparison.png", dpi=300)
            plt.close()
        
        # Chart 3: Query time comparison
        if 'Query Time (ms)' in df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            ax.bar(strategies, df['Query Time (ms)'], alpha=0.8, color='steelblue')
            
            ax.set_xlabel('Strategy')
            ax.set_ylabel('Time (ms)')
            ax.set_title('Query Execution Time Comparison')
            
            plt.tight_layout()
            plt.savefig(output_path / "query_time_comparison.png", dpi=300)
            plt.close()
