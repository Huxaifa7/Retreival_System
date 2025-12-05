"""
Command-line interface for the Enhanced IR System.

This module provides CLI commands for data ingestion, indexing, search,
and evaluation using the Click framework.
"""

import click
import json
import time
from pathlib import Path
from typing import Optional, List
import sys

from src.data_ingestion import DataIngestion
from src.text_preprocessing import TextPreprocessor
from src.boolean_index import BooleanIndex
from src.tfidf_index import TFIDFIndex
from src.bm25_index import BM25Index
from src.embedding_index import EmbeddingIndex
from src.query_processor import QueryProcessor
from src.retrieval_engine import RetrievalEngine
from src.hybrid_ranker import HybridRanker
from src.reranker import Reranker
from src.evaluator import Evaluator
from src.config_loader import ConfigLoader
from src.models import Article, ProcessedDocument


@click.group()
@click.option('--config', '-c', default='config/default_config.yaml',
              help='Path to configuration file')
@click.pass_context
def cli(ctx, config):
    """
    Enhanced Information Retrieval System CLI.
    
    A local, reproducible search engine for news articles supporting
    multiple retrieval strategies: Boolean, TF-IDF, BM25, embedding-based,
    and hybrid ranking.
    """
    # Load configuration and store in context
    try:
        config_loader = ConfigLoader(config)
        ctx.ensure_object(dict)
        ctx.obj['config'] = config_loader
        ctx.obj['config_path'] = config
    except Exception as e:
        click.echo(f"Error loading configuration: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--format', '-f', type=click.Choice(['csv', 'json', 'auto']),
              default='auto', help='Input file format')
@click.option('--output', '-o', type=click.Path(),
              help='Output path for processed data (default: data/processed/articles.json)')
@click.pass_context
def ingest(ctx, input_file, format, output):
    """
    Ingest articles from CSV or JSON files.
    
    Loads articles from the specified file, validates them, removes duplicates,
    and saves the processed data for indexing.
    
    Example:
        ir-system ingest data/raw/articles.csv
        ir-system ingest data/raw/articles.json --format json
    """
    click.echo(f"Ingesting articles from {input_file}...")
    
    config = ctx.obj['config']
    
    # Set default output path if not provided
    if output is None:
        processed_dir = config.get('paths.processed_data', 'data/processed/')
        output = Path(processed_dir) / 'articles.json'
    
    try:
        # Initialize data ingestion
        ingestion = DataIngestion()
        
        # Load articles
        click.echo(f"Loading articles (format: {format})...")
        articles = ingestion.load_articles(input_file, format=format)
        
        click.echo(f"Loaded {len(articles)} unique articles")
        
        # Save processed data
        click.echo(f"Saving processed data to {output}...")
        ingestion.save_raw_data(articles, str(output))
        
        click.echo(click.style("✓ Ingestion complete!", fg='green', bold=True))
        click.echo(f"  Articles loaded: {len(articles)}")
        click.echo(f"  Output file: {output}")
        
    except Exception as e:
        click.echo(click.style(f"✗ Error during ingestion: {e}", fg='red', bold=True), err=True)
        sys.exit(1)


@cli.command()
@click.option('--input', '-i', type=click.Path(exists=True),
              help='Input articles file (default: data/processed/articles.json)')
@click.option('--indices-dir', '-d', type=click.Path(),
              help='Directory to save indices (default: data/indices/)')
@click.option('--strategies', '-s', multiple=True,
              type=click.Choice(['boolean', 'tfidf', 'bm25', 'embedding', 'all']),
              default=['all'], help='Index types to build')
@click.pass_context
def index(ctx, input, indices_dir, strategies):
    """
    Build search indices from ingested articles.
    
    Creates Boolean, TF-IDF, BM25, and/or embedding indices based on
    the specified strategies. Indices are saved to disk for later use.
    
    Example:
        ir-system index
        ir-system index --strategies boolean --strategies tfidf
        ir-system index --input data/processed/articles.json
    """
    config = ctx.obj['config']
    
    # Set default paths
    if input is None:
        processed_dir = config.get('paths.processed_data', 'data/processed/')
        input = Path(processed_dir) / 'articles.json'
    
    if indices_dir is None:
        indices_dir = config.get('paths.indices', 'data/indices/')
    
    indices_path = Path(indices_dir)
    indices_path.mkdir(parents=True, exist_ok=True)
    
    # Expand 'all' strategy
    if 'all' in strategies:
        strategies = ['boolean', 'tfidf', 'bm25', 'embedding']
    
    click.echo(f"Building indices from {input}...")
    click.echo(f"Strategies: {', '.join(strategies)}")
    
    try:
        # Load articles
        click.echo("Loading articles...")
        ingestion = DataIngestion()
        articles = ingestion.load_articles(str(input), format='json', skip_dedup=True)
        click.echo(f"Loaded {len(articles)} articles")
        
        # Initialize preprocessor
        click.echo("Initializing text preprocessor...")
        preprocessor = TextPreprocessor(
            lowercase=config.get('preprocessing.lowercase', True),
            remove_stopwords=config.get('preprocessing.remove_stopwords', True),
            lemmatize=config.get('preprocessing.lemmatize', True),
            extract_entities=config.get('preprocessing.extract_entities', True),
            ngram_range=tuple(config.get('preprocessing.ngram_range', [1, 3]))
        )
        
        # Preprocess documents
        click.echo("Preprocessing documents...")
        processed_docs = []
        with click.progressbar(articles, label='Processing') as bar:
            for article in bar:
                processed = preprocessor.preprocess(article.content)
                processed_doc = ProcessedDocument(
                    id=article.id,
                    tokens=processed['tokens'],
                    lemmas=processed['lemmas'],
                    entities=processed['entities'],
                    ngrams=processed['ngrams'],
                    original=article
                )
                processed_docs.append(processed_doc)
        
        click.echo(f"Preprocessed {len(processed_docs)} documents")
        
        # Build indices based on strategies
        if 'boolean' in strategies:
            click.echo("\nBuilding Boolean index...")
            boolean_index = BooleanIndex()
            boolean_index.build(processed_docs)
            boolean_path = indices_path / 'boolean_index.pkl'
            boolean_index.save(str(boolean_path))
            click.echo(f"  ✓ Boolean index saved to {boolean_path}")
        
        if 'tfidf' in strategies:
            click.echo("\nBuilding TF-IDF index...")
            tfidf_index = TFIDFIndex(
                entity_boost_factor=config.get('indexing.entity_boost_factor', 1.5)
            )
            tfidf_index.build(processed_docs)
            tfidf_path = indices_path / 'tfidf_index.pkl'
            tfidf_index.save(str(tfidf_path))
            click.echo(f"  ✓ TF-IDF index saved to {tfidf_path}")
        
        if 'bm25' in strategies:
            click.echo("\nBuilding BM25 index...")
            bm25_index = BM25Index(
                k1=config.get('indexing.bm25_k1', 1.5),
                b=config.get('indexing.bm25_b', 0.75)
            )
            bm25_index.build(processed_docs)
            bm25_path = indices_path / 'bm25_index.pkl'
            bm25_index.save(str(bm25_path))
            click.echo(f"  ✓ BM25 index saved to {bm25_path}")
        
        if 'embedding' in strategies:
            if config.get('indexing.use_embeddings', True):
                click.echo("\nBuilding embedding index...")
                embedding_model = config.get('indexing.embedding_model', 'all-MiniLM-L6-v2')
                click.echo(f"  Using model: {embedding_model}")
                
                embedding_index = EmbeddingIndex(model_name=embedding_model)
                embedding_index.build(processed_docs)
                embedding_path = indices_path / 'embedding_index.pkl'
                embedding_index.save(str(embedding_path))
                click.echo(f"  ✓ Embedding index saved to {embedding_path}")
            else:
                click.echo("  ⚠ Embedding indexing disabled in configuration", fg='yellow')
        
        click.echo(click.style("\n✓ Indexing complete!", fg='green', bold=True))
        
    except Exception as e:
        click.echo(click.style(f"✗ Error during indexing: {e}", fg='red', bold=True), err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command()
@click.argument('query', type=str)
@click.option('--strategy', '-s',
              type=click.Choice(['boolean', 'tfidf', 'bm25', 'embedding', 'hybrid']),
              help='Retrieval strategy (default: from config)')
@click.option('--indices-dir', '-d', type=click.Path(exists=True),
              help='Directory containing indices (default: data/indices/)')
@click.option('--top-k', '-k', type=int,
              help='Number of results to return (default: from config)')
@click.option('--operator', type=click.Choice(['AND', 'OR', 'NOT']),
              default='AND', help='Boolean operator (for boolean strategy)')
@click.option('--expand', is_flag=True, help='Enable query expansion')
@click.option('--rerank', is_flag=True, help='Enable reranking of top results')
@click.option('--output', '-o', type=click.Path(),
              help='Save results to JSON file')
@click.pass_context
def search(ctx, query, strategy, indices_dir, top_k, operator, expand, rerank, output):
    """
    Search for articles using the specified query and strategy.
    
    Executes a search query using one of the available retrieval strategies
    and displays ranked results with scores and snippets.
    
    Example:
        ir-system search "machine learning"
        ir-system search "AI" --strategy bm25 --top-k 5
        ir-system search "neural networks" --strategy hybrid --rerank
    """
    config = ctx.obj['config']
    
    # Set defaults from config
    if strategy is None:
        strategy = config.get('retrieval.default_strategy', 'hybrid')
    
    if top_k is None:
        top_k = config.get('retrieval.top_k', 10)
    
    if indices_dir is None:
        indices_dir = config.get('paths.indices', 'data/indices/')
    
    indices_path = Path(indices_dir)
    
    click.echo(f"Searching for: {click.style(query, fg='cyan', bold=True)}")
    click.echo(f"Strategy: {strategy}")
    click.echo(f"Top-k: {top_k}")
    
    try:
        # Load articles for displaying results
        processed_dir = config.get('paths.processed_data', 'data/processed/')
        articles_path = Path(processed_dir) / 'articles.json'
        
        click.echo("Loading articles...")
        ingestion = DataIngestion()
        articles = ingestion.load_articles(str(articles_path), format='json', skip_dedup=True)
        articles_dict = {article.id: article for article in articles}
        
        # Initialize preprocessor
        preprocessor = TextPreprocessor(
            lowercase=config.get('preprocessing.lowercase', True),
            remove_stopwords=config.get('preprocessing.remove_stopwords', True),
            lemmatize=config.get('preprocessing.lemmatize', True),
            extract_entities=config.get('preprocessing.extract_entities', True),
            ngram_range=tuple(config.get('preprocessing.ngram_range', [1, 3]))
        )
        
        # Initialize query processor
        query_processor = QueryProcessor(preprocessor)
        
        # Process query
        click.echo("Processing query...")
        processed_query = query_processor.process_query(query, expand_query=expand)
        
        # Load required indices
        indices = {}
        start_time = time.time()
        
        if strategy in ['boolean', 'hybrid']:
            boolean_path = indices_path / 'boolean_index.pkl'
            if boolean_path.exists():
                indices['boolean'] = BooleanIndex.load(str(boolean_path))
            elif strategy == 'boolean':
                raise FileNotFoundError(f"Boolean index not found at {boolean_path}")
        
        if strategy in ['tfidf', 'hybrid']:
            tfidf_path = indices_path / 'tfidf_index.pkl'
            if tfidf_path.exists():
                indices['tfidf'] = TFIDFIndex.load(str(tfidf_path))
            elif strategy == 'tfidf':
                raise FileNotFoundError(f"TF-IDF index not found at {tfidf_path}")
        
        if strategy in ['bm25', 'hybrid']:
            bm25_path = indices_path / 'bm25_index.pkl'
            if bm25_path.exists():
                indices['bm25'] = BM25Index.load(str(bm25_path))
            elif strategy == 'bm25':
                raise FileNotFoundError(f"BM25 index not found at {bm25_path}")
        
        if strategy in ['embedding', 'hybrid']:
            embedding_path = indices_path / 'embedding_index.pkl'
            if embedding_path.exists():
                indices['embedding'] = EmbeddingIndex.load(str(embedding_path))
            elif strategy == 'embedding':
                raise FileNotFoundError(f"Embedding index not found at {embedding_path}")
        
        # Initialize retrieval engine
        retrieval_engine = RetrievalEngine(
            boolean_index=indices.get('boolean'),
            tfidf_index=indices.get('tfidf'),
            bm25_index=indices.get('bm25'),
            embedding_index=indices.get('embedding')
        )
        
        # Execute search
        click.echo(f"Executing {strategy} search...")
        
        if strategy == 'boolean':
            results = retrieval_engine.boolean_search(processed_query.lemmas, operator=operator)
            # Limit results for boolean
            results = results[:top_k]
        
        elif strategy == 'tfidf':
            results = retrieval_engine.tfidf_search(processed_query.lemmas, k=top_k)
        
        elif strategy == 'bm25':
            results = retrieval_engine.bm25_search(processed_query.lemmas, k=top_k)
        
        elif strategy == 'embedding':
            results = retrieval_engine.embedding_search(query, k=top_k)
        
        elif strategy == 'hybrid':
            # Get results from each strategy
            bm25_results = retrieval_engine.bm25_search(processed_query.lemmas, k=top_k * 2)
            tfidf_results = retrieval_engine.tfidf_search(processed_query.lemmas, k=top_k * 2)
            embedding_results = retrieval_engine.embedding_search(query, k=top_k * 2)
            
            # Combine using hybrid ranker
            hybrid_ranker = HybridRanker(
                alpha=config.get('hybrid_weights.alpha', 0.4),
                beta=config.get('hybrid_weights.beta', 0.3),
                gamma=config.get('hybrid_weights.gamma', 0.3)
            )
            
            results = hybrid_ranker.rank(bm25_results, tfidf_results, embedding_results, k=top_k)
        
        query_time = (time.time() - start_time) * 1000  # Convert to ms
        
        # Apply reranking if requested
        if rerank and len(results) > 0:
            click.echo("Reranking results...")
            reranker = Reranker(indices.get('embedding'))
            rerank_n = min(config.get('retrieval.rerank_top_n', 20), len(results))
            results = reranker.rerank(results, query, top_n=rerank_n)
        
        # Display results
        click.echo(f"\n{click.style('Search Results', fg='green', bold=True)}")
        click.echo(f"Query time: {query_time:.2f}ms")
        click.echo(f"Found {len(results)} results\n")
        
        if len(results) == 0:
            click.echo("No results found.")
        else:
            for i, (doc_id, score) in enumerate(results, 1):
                article = articles_dict.get(doc_id)
                if article:
                    click.echo(f"{click.style(f'{i}.', fg='cyan', bold=True)} "
                             f"{click.style(article.title, fg='white', bold=True)}")
                    click.echo(f"   Score: {score:.4f}")
                    
                    # Generate snippet
                    if rerank and indices.get('embedding'):
                        snippet = Reranker.generate_snippet(
                            article.content,
                            processed_query.tokens,
                            max_length=200
                        )
                        # Highlight terms
                        highlighted = Reranker.highlight_terms(
                            snippet,
                            processed_query.tokens,
                            processed_query.entities
                        )
                        click.echo(f"   {highlighted}")
                    else:
                        # Simple snippet
                        snippet = article.content[:200] + "..." if len(article.content) > 200 else article.content
                        click.echo(f"   {snippet}")
                    
                    click.echo()
        
        # Save results if output specified
        if output:
            results_data = {
                'query': query,
                'strategy': strategy,
                'top_k': top_k,
                'query_time_ms': query_time,
                'results': [
                    {
                        'rank': i,
                        'doc_id': doc_id,
                        'score': score,
                        'title': articles_dict.get(doc_id).title if articles_dict.get(doc_id) else None
                    }
                    for i, (doc_id, score) in enumerate(results, 1)
                ]
            }
            
            with open(output, 'w') as f:
                json.dump(results_data, f, indent=2)
            
            click.echo(f"Results saved to {output}")
        
    except Exception as e:
        click.echo(click.style(f"✗ Error during search: {e}", fg='red', bold=True), err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


@cli.command()
@click.option('--queries-file', '-q', type=click.Path(exists=True), required=True,
              help='JSON file containing queries and relevance judgments')
@click.option('--indices-dir', '-d', type=click.Path(exists=True),
              help='Directory containing indices (default: data/indices/)')
@click.option('--strategies', '-s', multiple=True,
              type=click.Choice(['boolean', 'tfidf', 'bm25', 'embedding', 'hybrid', 'all']),
              default=['all'], help='Strategies to evaluate')
@click.option('--output-dir', '-o', type=click.Path(),
              help='Directory to save evaluation results (default: data/results/)')
@click.option('--k-values', multiple=True, type=int,
              help='K values for metrics (default: from config)')
@click.pass_context
def evaluate(ctx, queries_file, indices_dir, strategies, output_dir, k_values):
    """
    Evaluate retrieval strategies using test queries.
    
    Runs evaluation on multiple retrieval strategies using a set of queries
    with relevance judgments. Computes metrics like Precision@k, Recall@k,
    nDCG@k, and MAP, and generates comparison reports.
    
    The queries file should be a JSON file with format:
    [
        {
            "query": "machine learning",
            "relevant_docs": [1, 5, 10],
            "relevance_scores": {"1": 3, "5": 2, "10": 1}
        },
        ...
    ]
    
    Example:
        ir-system evaluate --queries-file data/test_queries.json
        ir-system evaluate -q queries.json --strategies bm25 --strategies hybrid
    """
    config = ctx.obj['config']
    
    # Set defaults
    if indices_dir is None:
        indices_dir = config.get('paths.indices', 'data/indices/')
    
    if output_dir is None:
        output_dir = config.get('paths.results', 'data/results/')
    
    if not k_values:
        k_values = config.get('evaluation.k_values', [5, 10, 20])
    
    # Expand 'all' strategy
    if 'all' in strategies:
        strategies = ['boolean', 'tfidf', 'bm25', 'embedding', 'hybrid']
    
    indices_path = Path(indices_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    click.echo(f"Evaluating strategies: {', '.join(strategies)}")
    click.echo(f"K values: {', '.join(map(str, k_values))}")
    
    try:
        # Load queries
        click.echo(f"Loading queries from {queries_file}...")
        with open(queries_file, 'r') as f:
            queries_data = json.load(f)
        
        click.echo(f"Loaded {len(queries_data)} queries")
        
        # Load articles
        processed_dir = config.get('paths.processed_data', 'data/processed/')
        articles_path = Path(processed_dir) / 'articles.json'
        
        ingestion = DataIngestion()
        articles = ingestion.load_articles(str(articles_path), format='json', skip_dedup=True)
        
        # Initialize components
        preprocessor = TextPreprocessor(
            lowercase=config.get('preprocessing.lowercase', True),
            remove_stopwords=config.get('preprocessing.remove_stopwords', True),
            lemmatize=config.get('preprocessing.lemmatize', True),
            extract_entities=config.get('preprocessing.extract_entities', True),
            ngram_range=tuple(config.get('preprocessing.ngram_range', [1, 3]))
        )
        
        query_processor = QueryProcessor(preprocessor)
        evaluator = Evaluator()
        
        # Load indices
        indices = {}
        if 'boolean' in strategies or 'hybrid' in strategies:
            boolean_path = indices_path / 'boolean_index.pkl'
            if boolean_path.exists():
                indices['boolean'] = BooleanIndex.load(str(boolean_path))
        
        if 'tfidf' in strategies or 'hybrid' in strategies:
            tfidf_path = indices_path / 'tfidf_index.pkl'
            if tfidf_path.exists():
                indices['tfidf'] = TFIDFIndex.load(str(tfidf_path))
        
        if 'bm25' in strategies or 'hybrid' in strategies:
            bm25_path = indices_path / 'bm25_index.pkl'
            if bm25_path.exists():
                indices['bm25'] = BM25Index.load(str(bm25_path))
        
        if 'embedding' in strategies or 'hybrid' in strategies:
            embedding_path = indices_path / 'embedding_index.pkl'
            if embedding_path.exists():
                indices['embedding'] = EmbeddingIndex.load(str(embedding_path))
        
        retrieval_engine = RetrievalEngine(
            boolean_index=indices.get('boolean'),
            tfidf_index=indices.get('tfidf'),
            bm25_index=indices.get('bm25'),
            embedding_index=indices.get('embedding')
        )
        
        # Evaluate each strategy
        results = {
            'strategies': [],
            'precision_at_10': [],
            'recall_at_10': [],
            'ndcg_at_10': [],
            'map': [],
            'query_time_ms': []
        }
        
        for strategy in strategies:
            click.echo(f"\nEvaluating {strategy} strategy...")
            
            all_retrieved = []
            all_relevant = []
            all_relevance_scores = []
            query_times = []
            
            with click.progressbar(queries_data, label=f'{strategy:10s}') as bar:
                for query_item in bar:
                    query_text = query_item['query']
                    relevant_docs = set(query_item.get('relevant_docs', []))
                    relevance_scores = {
                        int(k): float(v) 
                        for k, v in query_item.get('relevance_scores', {}).items()
                    }
                    
                    # Process query
                    processed_query = query_processor.process_query(query_text)
                    
                    # Execute search and measure time
                    start_time = time.time()
                    
                    if strategy == 'boolean':
                        retrieved = retrieval_engine.boolean_search(processed_query.lemmas)
                        retrieved = [doc_id for doc_id, _ in retrieved[:max(k_values)]]
                    elif strategy == 'tfidf':
                        retrieved = retrieval_engine.tfidf_search(processed_query.lemmas, k=max(k_values))
                        retrieved = [doc_id for doc_id, _ in retrieved]
                    elif strategy == 'bm25':
                        retrieved = retrieval_engine.bm25_search(processed_query.lemmas, k=max(k_values))
                        retrieved = [doc_id for doc_id, _ in retrieved]
                    elif strategy == 'embedding':
                        retrieved = retrieval_engine.embedding_search(query_text, k=max(k_values))
                        retrieved = [doc_id for doc_id, _ in retrieved]
                    elif strategy == 'hybrid':
                        bm25_results = retrieval_engine.bm25_search(processed_query.lemmas, k=max(k_values) * 2)
                        tfidf_results = retrieval_engine.tfidf_search(processed_query.lemmas, k=max(k_values) * 2)
                        embedding_results = retrieval_engine.embedding_search(query_text, k=max(k_values) * 2)
                        
                        hybrid_ranker = HybridRanker(
                            alpha=config.get('hybrid_weights.alpha', 0.4),
                            beta=config.get('hybrid_weights.beta', 0.3),
                            gamma=config.get('hybrid_weights.gamma', 0.3)
                        )
                        
                        combined = hybrid_ranker.rank(bm25_results, tfidf_results, embedding_results, k=max(k_values))
                        retrieved = [doc_id for doc_id, _ in combined]
                    
                    query_time = (time.time() - start_time) * 1000
                    
                    all_retrieved.append(retrieved)
                    all_relevant.append(relevant_docs)
                    all_relevance_scores.append(relevance_scores)
                    query_times.append(query_time)
            
            # Compute metrics
            precision_10 = np.mean([
                evaluator.precision_at_k(retrieved, relevant, 10)
                for retrieved, relevant in zip(all_retrieved, all_relevant)
            ])
            
            recall_10 = np.mean([
                evaluator.recall_at_k(retrieved, relevant, 10)
                for retrieved, relevant in zip(all_retrieved, all_relevant)
            ])
            
            ndcg_10 = np.mean([
                evaluator.ndcg_at_k(retrieved, relevance_scores, 10)
                for retrieved, relevance_scores in zip(all_retrieved, all_relevance_scores)
            ])
            
            map_score = evaluator.mean_average_precision(all_retrieved, all_relevant)
            
            avg_query_time = np.mean(query_times)
            
            # Store results
            results['strategies'].append(strategy)
            results['precision_at_10'].append(precision_10)
            results['recall_at_10'].append(recall_10)
            results['ndcg_at_10'].append(ndcg_10)
            results['map'].append(map_score)
            results['query_time_ms'].append(avg_query_time)
            
            # Display results
            click.echo(f"  P@10: {precision_10:.4f}")
            click.echo(f"  R@10: {recall_10:.4f}")
            click.echo(f"  nDCG@10: {ndcg_10:.4f}")
            click.echo(f"  MAP: {map_score:.4f}")
            click.echo(f"  Avg query time: {avg_query_time:.2f}ms")
        
        # Generate report
        click.echo(f"\nGenerating evaluation report...")
        evaluator.generate_report(results, str(output_path))
        
        click.echo(click.style("\n✓ Evaluation complete!", fg='green', bold=True))
        click.echo(f"Results saved to {output_path}")
        
    except Exception as e:
        click.echo(click.style(f"✗ Error during evaluation: {e}", fg='red', bold=True), err=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    cli(obj={})
