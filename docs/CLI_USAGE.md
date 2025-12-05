# CLI Usage Guide

The Enhanced IR System provides a command-line interface for all major operations including data ingestion, indexing, search, and evaluation.

## Installation

Ensure all dependencies are installed:

```bash
pip install -r requirements.txt
```

Download required NLP models:

```bash
python scripts/download_models.py
```

## Basic Usage

The CLI can be invoked using:

```bash
python ir_system.py [OPTIONS] COMMAND [ARGS]...
```

Or directly:

```bash
python -m src.cli [OPTIONS] COMMAND [ARGS]...
```

## Global Options

- `--config, -c PATH`: Path to configuration file (default: `config/default_config.yaml`)
- `--help`: Show help message and exit

## Commands

### 1. Ingest

Load and process articles from CSV or JSON files.

**Usage:**
```bash
python ir_system.py ingest INPUT_FILE [OPTIONS]
```

**Options:**
- `--format, -f [csv|json|auto]`: Input file format (default: auto-detect)
- `--output, -o PATH`: Output path for processed data (default: `data/processed/articles.json`)

**Examples:**
```bash
# Ingest from CSV file
python ir_system.py ingest data/raw/articles.csv

# Ingest from JSON with explicit format
python ir_system.py ingest data/raw/articles.json --format json

# Specify custom output path
python ir_system.py ingest data/raw/articles.csv --output data/my_articles.json
```

**Output:**
- Validates articles and removes duplicates
- Saves processed articles to JSON format
- Displays statistics about loaded articles

---

### 2. Index

Build search indices from ingested articles.

**Usage:**
```bash
python ir_system.py index [OPTIONS]
```

**Options:**
- `--input, -i PATH`: Input articles file (default: `data/processed/articles.json`)
- `--indices-dir, -d PATH`: Directory to save indices (default: `data/indices/`)
- `--strategies, -s [boolean|tfidf|bm25|embedding|all]`: Index types to build (can specify multiple)

**Examples:**
```bash
# Build all indices
python ir_system.py index

# Build specific indices
python ir_system.py index --strategies boolean --strategies tfidf

# Build from custom input file
python ir_system.py index --input data/my_articles.json

# Save to custom directory
python ir_system.py index --indices-dir data/my_indices/
```

**Output:**
- Preprocesses all documents
- Builds specified indices
- Saves indices to disk for later use
- Shows progress bar during processing

**Index Types:**
- `boolean`: Inverted index for Boolean retrieval
- `tfidf`: TF-IDF weighted vectors
- `bm25`: BM25 statistics (term frequencies, document lengths)
- `embedding`: Dense vector embeddings using sentence-transformers
- `all`: Build all index types

---

### 3. Search

Execute search queries using various retrieval strategies.

**Usage:**
```bash
python ir_system.py search QUERY [OPTIONS]
```

**Options:**
- `--strategy, -s [boolean|tfidf|bm25|embedding|hybrid]`: Retrieval strategy (default: from config)
- `--indices-dir, -d PATH`: Directory containing indices (default: `data/indices/`)
- `--top-k, -k INTEGER`: Number of results to return (default: from config)
- `--operator [AND|OR|NOT]`: Boolean operator for boolean strategy (default: AND)
- `--expand`: Enable query expansion using synonyms
- `--rerank`: Enable reranking of top results
- `--output, -o PATH`: Save results to JSON file

**Examples:**
```bash
# Basic search with default strategy
python ir_system.py search "machine learning"

# Search with specific strategy
python ir_system.py search "artificial intelligence" --strategy bm25

# Limit number of results
python ir_system.py search "neural networks" --top-k 5

# Boolean search with OR operator
python ir_system.py search "AI machine learning" --strategy boolean --operator OR

# Hybrid search with reranking
python ir_system.py search "deep learning" --strategy hybrid --rerank

# Query expansion
python ir_system.py search "computer" --expand

# Save results to file
python ir_system.py search "NLP" --output results.json
```

**Output:**
- Displays ranked results with scores
- Shows article titles and snippets
- Highlights query terms in snippets (when reranking is enabled)
- Reports query execution time

**Retrieval Strategies:**
- `boolean`: Logical AND/OR/NOT matching
- `tfidf`: TF-IDF cosine similarity
- `bm25`: BM25 probabilistic ranking
- `embedding`: Semantic similarity using embeddings
- `hybrid`: Weighted combination of BM25, TF-IDF, and embeddings

---

### 4. Evaluate

Evaluate retrieval strategies using test queries with relevance judgments.

**Usage:**
```bash
python ir_system.py evaluate [OPTIONS]
```

**Options:**
- `--queries-file, -q PATH`: JSON file containing queries and relevance judgments (required)
- `--indices-dir, -d PATH`: Directory containing indices (default: `data/indices/`)
- `--strategies, -s [boolean|tfidf|bm25|embedding|hybrid|all]`: Strategies to evaluate (can specify multiple)
- `--output-dir, -o PATH`: Directory to save evaluation results (default: `data/results/`)
- `--k-values INTEGER`: K values for metrics (can specify multiple, default: from config)

**Query File Format:**

The queries file should be a JSON file with the following structure:

```json
[
  {
    "query": "machine learning",
    "relevant_docs": [1, 5, 10],
    "relevance_scores": {
      "1": 3,
      "5": 2,
      "10": 1
    }
  },
  {
    "query": "neural networks",
    "relevant_docs": [2, 7],
    "relevance_scores": {
      "2": 3,
      "7": 2
    }
  }
]
```

**Examples:**
```bash
# Evaluate all strategies
python ir_system.py evaluate --queries-file data/test_queries.json

# Evaluate specific strategies
python ir_system.py evaluate -q queries.json --strategies bm25 --strategies hybrid

# Custom output directory
python ir_system.py evaluate -q queries.json --output-dir results/

# Specify K values
python ir_system.py evaluate -q queries.json --k-values 5 --k-values 10 --k-values 20
```

**Output:**
- Computes metrics: Precision@k, Recall@k, nDCG@k, MAP
- Measures average query execution time
- Generates comparison charts
- Saves results to CSV and PNG files

**Generated Files:**
- `evaluation_summary.csv`: Table of metrics for all strategies
- `precision_recall_comparison.png`: Bar chart comparing P@10 and R@10
- `ranking_quality_comparison.png`: Bar chart comparing nDCG@10 and MAP
- `query_time_comparison.png`: Bar chart comparing query execution times

---

## Configuration

The CLI uses a YAML configuration file to set default parameters. The default configuration is located at `config/default_config.yaml`.

**Using Custom Configuration:**

```bash
python ir_system.py --config my_config.yaml search "query"
```

**Configuration Sections:**

- `preprocessing`: Text preprocessing options
- `indexing`: Index building parameters
- `retrieval`: Default retrieval settings
- `hybrid_weights`: Weights for hybrid ranking (alpha, beta, gamma)
- `evaluation`: Evaluation metrics and K values
- `paths`: Default paths for data and indices

See `docs/CONFIGURATION.md` for detailed configuration options.

---

## Complete Workflow Example

Here's a complete workflow from ingestion to search:

```bash
# 1. Ingest articles
python ir_system.py ingest data/raw/articles.csv

# 2. Build all indices
python ir_system.py index

# 3. Search with different strategies
python ir_system.py search "machine learning" --strategy bm25
python ir_system.py search "artificial intelligence" --strategy hybrid --rerank

# 4. Evaluate strategies (if you have test queries)
python ir_system.py evaluate --queries-file data/test_queries.json
```

---

## Tips and Best Practices

1. **Start with BM25**: For most use cases, BM25 provides good results with fast query times.

2. **Use Hybrid for Best Quality**: Hybrid ranking combines multiple strategies for improved accuracy.

3. **Enable Reranking**: For the best results, use `--rerank` with hybrid search.

4. **Query Expansion**: Use `--expand` when searching for concepts with multiple related terms.

5. **Boolean Search**: Use Boolean search with OR operator for broad recall, AND for precision.

6. **Index Once, Search Many**: Build indices once and reuse them for multiple searches.

7. **Evaluation**: Always evaluate on a test set before deploying to production.

---

## Troubleshooting

**Index not found error:**
- Make sure you've run the `index` command before searching
- Check that the indices directory path is correct

**Out of memory during indexing:**
- Reduce the corpus size or process in batches
- Disable embedding indexing if not needed

**Slow embedding search:**
- Embeddings are computationally expensive
- Consider using BM25 or TF-IDF for faster results
- Use smaller embedding models (e.g., `all-MiniLM-L6-v2`)

**No results found:**
- Try query expansion with `--expand`
- Use Boolean search with OR operator for broader matching
- Check that your query terms appear in the corpus

---

## Advanced Usage

### Batch Processing

Process multiple queries from a file:

```bash
# Create a queries file
cat > queries.txt << EOF
machine learning
artificial intelligence
neural networks
EOF

# Process each query
while read query; do
  python ir_system.py search "$query" --output "results_${query// /_}.json"
done < queries.txt
```

### Custom Hybrid Weights

Modify `config/default_config.yaml` to adjust hybrid ranking weights:

```yaml
hybrid_weights:
  alpha: 0.5  # BM25 weight
  beta: 0.3   # TF-IDF weight
  gamma: 0.2  # Embedding weight
```

### Performance Benchmarking

Compare query times across strategies:

```bash
for strategy in boolean tfidf bm25 embedding hybrid; do
  echo "Testing $strategy..."
  python ir_system.py search "test query" --strategy $strategy
done
```

---

## See Also

- [Configuration Guide](CONFIGURATION.md)
- [README](../README.md)
- [Design Document](../.kiro/specs/enhanced-ir-system/design.md)
