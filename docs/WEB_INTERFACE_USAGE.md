# Web Interface Usage Guide

## Overview

The Enhanced IR System provides a local Streamlit web interface for interactive searching and result exploration. The interface supports all retrieval strategies and provides real-time configuration of hybrid weights.

## Prerequisites

1. **System Setup**: Ensure indices are built using the CLI:
   ```bash
   python -m src.cli ingest data/raw/articles.csv
   python -m src.cli index
   ```

2. **Dependencies**: Install Streamlit (included in requirements.txt):
   ```bash
   pip install streamlit
   ```

## Running the Web Interface

### Start the Interface

```bash
streamlit run src/web_interface.py
```

The interface will open in your default web browser at `http://localhost:8501`

### Alternative: Specify Port

```bash
streamlit run src/web_interface.py --server.port 8502
```

## Using the Interface

### 1. Load the System

**Sidebar → System Setup**

1. Verify the config path (default: `config/default_config.yaml`)
2. Verify the indices path (default: `data/indices`)
3. Click **"Load System"** button
4. Wait for confirmation: "✅ System loaded successfully"

### 2. Configure Search Parameters

**Sidebar → Retrieval Strategy**

- Select from: Boolean, TF-IDF, BM25, Embedding, or Hybrid

**Sidebar → Search Parameters**

- **Top K Results**: Number of results to return (1-50)
- **Enable Query Expansion**: Use synonyms to expand query terms
- **Enable Reranking**: Apply semantic reranking to top results

### 3. Configure Hybrid Weights (Hybrid Strategy Only)

**Sidebar → Hybrid Weights**

Adjust the weights for combining retrieval strategies:

- **BM25 Weight (α)**: Weight for BM25 scores (0.0-1.0)
- **TF-IDF Weight (β)**: Weight for TF-IDF scores (0.0-1.0)
- **Embedding Weight (γ)**: Weight for embedding scores (0.0-1.0)

**Recommended**: Weights should sum to 1.0 for balanced combination.

### 4. Execute Search

1. Enter your query in the search box
2. Click **"Search"** button
3. View results with:
   - Relevance scores
   - Highlighted snippets
   - Query execution time
   - Document count

### 5. Explore Results

Each result displays:

- **Rank**: Position in result list
- **Title**: Document title
- **Score**: Relevance score (higher is better)
- **Snippet**: Relevant excerpt with highlighted terms
  - Yellow highlight: Query terms
  - Green highlight: Named entities
- **Expandable Content**: Click to view full document text and metadata

## Features

### Query Input Form
- Text input for natural language queries
- Real-time search execution
- Query expansion support

### Strategy Selection
- **Boolean**: Logical AND/OR matching
- **TF-IDF**: Term frequency-inverse document frequency
- **BM25**: Probabilistic ranking function
- **Embedding**: Semantic similarity using dense vectors
- **Hybrid**: Weighted combination of BM25, TF-IDF, and embeddings

### Results Display
- Ranked list with relevance scores
- Contextual snippets with query terms
- Highlighted named entities
- Full document content on demand
- Metadata display

### Configuration Panel
- Real-time weight adjustment for hybrid ranking
- Visual feedback on weight sum
- Configurable top-k results
- Toggle query expansion and reranking

### Evaluation Metrics
- Query execution time
- Number of results found
- System information (document count)

## Example Queries

### Simple Queries
```
artificial intelligence
machine learning healthcare
climate change policy
```

### Boolean Queries (Boolean Strategy)
```
python AND programming
data OR analytics
machine learning NOT deep
```

### Entity-Focused Queries
```
Apple Inc financial results
COVID-19 vaccine development
Tesla electric vehicles
```

### Multi-Word Phrases
```
"natural language processing"
"renewable energy sources"
"quantum computing applications"
```

## Tips for Best Results

### Strategy Selection

- **Boolean**: Best for precise term matching
- **TF-IDF**: Good for keyword-based retrieval
- **BM25**: Excellent general-purpose ranking
- **Embedding**: Best for semantic/conceptual queries
- **Hybrid**: Recommended for most queries (combines strengths)

### Query Expansion

- Enable for broader recall
- Useful for short queries
- May reduce precision for very specific queries

### Reranking

- Enable for improved top results
- Applies semantic similarity refinement
- Slight performance overhead

### Hybrid Weights

**Default (Balanced)**:
- α=0.4 (BM25), β=0.3 (TF-IDF), γ=0.3 (Embedding)

**Keyword-Focused**:
- α=0.5 (BM25), β=0.4 (TF-IDF), γ=0.1 (Embedding)

**Semantic-Focused**:
- α=0.2 (BM25), β=0.2 (TF-IDF), γ=0.6 (Embedding)

## Troubleshooting

### "Indices directory not found"

**Solution**: Build indices first using CLI:
```bash
python -m src.cli index
```

### "Config file not found"

**Solution**: Create config file or use defaults:
```bash
cp config/default_config.yaml config/my_config.yaml
```

### No Results Found

**Possible causes**:
- Query terms not in corpus
- Too restrictive Boolean query
- Try different strategy or enable query expansion

### Slow Performance

**Solutions**:
- Reduce top-k value
- Disable reranking for faster results
- Use Boolean or BM25 instead of Embedding/Hybrid

### Port Already in Use

**Solution**: Specify different port:
```bash
streamlit run src/web_interface.py --server.port 8502
```

## System Requirements

- **RAM**: 4GB minimum, 8GB recommended
- **Storage**: 2GB for models and indices
- **Browser**: Modern browser (Chrome, Firefox, Safari, Edge)
- **Python**: 3.9 or higher

## Local Operation

The web interface operates entirely locally:
- No external API calls
- No internet connection required (after setup)
- All data stays on your machine
- Reproducible results

## Advanced Usage

### Custom Configuration

Edit `config/default_config.yaml` to customize:
- Preprocessing options
- Index parameters
- Default hybrid weights
- Model selection

### Batch Queries

For batch evaluation, use the CLI instead:
```bash
python -m src.cli evaluate queries.txt --output results.json
```

### Integration

The web interface can be embedded in other applications:

```python
from src.web_interface import IRWebInterface

# Initialize
interface = IRWebInterface()
interface.load_system()
interface.load_indices()

# Execute search programmatically
results = interface.execute_search(
    query="machine learning",
    strategy="Hybrid",
    top_k=10,
    enable_expansion=True,
    enable_reranking=True,
    alpha=0.4,
    beta=0.3,
    gamma=0.3
)
```

## Support

For issues or questions:
1. Check this documentation
2. Review CLI documentation: `docs/CLI_USAGE.md`
3. Check configuration guide: `docs/CONFIGURATION.md`
4. Review system logs for errors

## Next Steps

- Experiment with different strategies
- Adjust hybrid weights for your use case
- Build custom indices for your documents
- Integrate with your workflow
