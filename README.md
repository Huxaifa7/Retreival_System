# Enhanced Information Retrieval System

A local, reproducible search engine for news articles that combines traditional keyword-based retrieval (Boolean, TF-IDF, BM25) with modern semantic techniques (embeddings) and linguistic enhancements (NER, n-grams).

## Features

- **Multiple Retrieval Strategies**: Boolean, TF-IDF, BM25, and embedding-based search
- **Hybrid Ranking**: Combines multiple strategies for improved accuracy
- **Named Entity Recognition**: Identifies and weights important entities
- **Semantic Search**: Uses sentence embeddings for meaning-based retrieval
- **Query Expansion**: Automatically expands queries with synonyms
- **Reranking**: Refines results using semantic similarity
- **Local Execution**: No external API dependencies - runs entirely offline
- **Comprehensive Evaluation**: Standard IR metrics (P@k, R@k, nDCG, MAP)
- **Dual Interface**: Command-line and web-based interfaces

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Download models and create sample data
python scripts/download_models.py
python scripts/create_sample_data.py

# Try the system
python -m src.cli ingest data/raw/sample_articles.csv
python -m src.cli index
python -m src.cli search "artificial intelligence" --strategy hybrid

# Or use the web interface
streamlit run src/web_interface.py
```

For detailed installation instructions, see [INSTALL.md](INSTALL.md).

## Project Structure

```
.
├── src/                    # Source code
│   ├── data_ingestion.py  # Article loading and validation
│   ├── text_preprocessing.py  # Text normalization and NER
│   ├── boolean_index.py   # Boolean retrieval
│   ├── tfidf_index.py     # TF-IDF retrieval
│   ├── bm25_index.py      # BM25 retrieval
│   ├── embedding_index.py # Semantic retrieval
│   ├── query_processor.py # Query processing
│   ├── retrieval_engine.py # Multi-strategy retrieval
│   ├── hybrid_ranker.py   # Score combination
│   ├── reranker.py        # Result refinement
│   ├── evaluator.py       # Performance metrics
│   ├── cli.py             # Command-line interface
│   └── web_interface.py   # Web interface
├── tests/                 # Comprehensive test suite
├── scripts/               # Setup and utility scripts
│   ├── download_models.py # Model download script
│   └── create_sample_data.py # Sample data generator
├── data/                  # Data storage
│   ├── raw/              # Input articles
│   ├── processed/        # Preprocessed data
│   ├── indices/          # Built indices
│   └── results/          # Evaluation results
├── config/               # Configuration files
├── docs/                 # Documentation
│   ├── CLI_USAGE.md      # CLI guide
│   ├── WEB_INTERFACE_USAGE.md  # Web UI guide
│   └── CONFIGURATION.md  # Configuration guide
├── requirements.txt      # Python dependencies
├── INSTALL.md           # Installation guide
└── README.md            # This file
```

## Documentation

- **[Installation Guide](INSTALL.md)** - Detailed setup instructions
- **[CLI Usage Guide](docs/CLI_USAGE.md)** - Command-line interface documentation
- **[Web Interface Guide](docs/WEB_INTERFACE_USAGE.md)** - Web UI documentation
- **[Configuration Guide](docs/CONFIGURATION.md)** - System configuration options

## Usage Examples

### Command-Line Interface

```bash
# Ingest articles from CSV or JSON
python -m src.cli ingest data/raw/articles.csv

# Build all indices
python -m src.cli index

# Search with different strategies
python -m src.cli search "machine learning" --strategy hybrid
python -m src.cli search "climate change" --strategy bm25 --top-k 10

# Enable query expansion and reranking
python -m src.cli search "neural networks" --expand --rerank

# Evaluate retrieval performance
python -m src.cli evaluate --queries-file data/raw/test_queries.json
```

### Web Interface

```bash
# Start the web interface
streamlit run src/web_interface.py

# Access at http://localhost:8501
```

The web interface provides:
- Interactive query input
- Strategy selection
- Real-time results with highlighting
- Configurable hybrid weights
- Performance metrics display

### Python API

```python
from src.ir_pipeline import IRPipeline

# Initialize pipeline
pipeline = IRPipeline(config_path="config/default_config.yaml")

# Ingest and index documents
pipeline.ingest_documents("data/raw/articles.csv")
pipeline.build_indices()

# Search
results = pipeline.search(
    query="artificial intelligence",
    strategy="hybrid",
    top_k=10,
    expand_query=True,
    rerank=True
)

# Display results
for result in results:
    print(f"{result.title} (score: {result.score:.3f})")
    print(f"  {result.snippet}")
```

## Testing

The system includes comprehensive tests:

```bash
# Run all tests
pytest

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test types
pytest -m unit          # Unit tests
pytest -m property      # Property-based tests
pytest -m integration   # Integration tests

# Run specific modules
pytest tests/test_retrieval_engine.py
pytest tests/test_hybrid_ranker.py
```

## System Requirements

- **Python**: 3.9 or higher
- **RAM**: 8GB minimum (16GB recommended)
- **Disk Space**: 2GB for models and indices
- **OS**: Windows, macOS, or Linux

## Key Technologies

- **NLP**: spaCy, NLTK
- **ML**: scikit-learn, sentence-transformers
- **IR**: rank-bm25, FAISS
- **Testing**: pytest, hypothesis
- **UI**: Streamlit, Click

## Performance

Typical performance on a modern laptop (8GB RAM, SSD):

- **Indexing**: ~1000 documents/minute
- **Query Time**: 
  - Boolean: <10ms
  - TF-IDF/BM25: 10-50ms
  - Embedding: 50-200ms
  - Hybrid: 100-300ms
- **Memory**: 
  - Boolean index: ~1MB per 1000 docs
  - TF-IDF/BM25: ~5MB per 1000 docs
  - Embeddings: ~50MB per 1000 docs

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## License

This project is licensed under the MIT License. See LICENSE file for details.

## Citation

If you use this system in your research, please cite:

```bibtex
@software{enhanced_ir_system,
  title = {Enhanced Information Retrieval System},
  author = {IR System Team},
  year = {2024},
  url = {https://github.com/your-repo/enhanced-ir-system}
}
```

## Acknowledgments

This system builds upon:
- spaCy for NLP processing
- sentence-transformers for embeddings
- FAISS for efficient similarity search
- rank-bm25 for BM25 implementation
