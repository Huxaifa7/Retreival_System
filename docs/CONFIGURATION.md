# Configuration System Documentation

## Overview

The Enhanced IR System uses a flexible YAML-based configuration system that allows you to customize all aspects of the system's behavior. The configuration system includes:

- **YAML file loading**: Load configuration from YAML files
- **Default values**: Comprehensive default configuration for all parameters
- **Validation**: Automatic validation of configuration values
- **Programmatic access**: Easy access to configuration values via Python API
- **Merging**: Merge partial configurations with defaults

## Configuration File Structure

The default configuration file is located at `config/default_config.yaml`:

```yaml
preprocessing:
  lowercase: true
  remove_stopwords: true
  lemmatize: true
  extract_entities: true
  ngram_range: [1, 3]
  stopwords_language: "english"

indexing:
  use_embeddings: true
  embedding_model: "all-MiniLM-L6-v2"
  bm25_k1: 1.5
  bm25_b: 0.75
  entity_boost_factor: 1.5

retrieval:
  default_strategy: "hybrid"
  top_k: 10
  rerank_top_n: 20

hybrid_weights:
  alpha: 0.4  # BM25
  beta: 0.3   # TF-IDF
  gamma: 0.3  # Embeddings

evaluation:
  metrics: ["precision", "recall", "ndcg", "map"]
  k_values: [5, 10, 20]

paths:
  raw_data: "data/raw/"
  processed_data: "data/processed/"
  indices: "data/indices/"
  models: "models/"
  results: "data/results/"

logging:
  level: "INFO"
  format: "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
```

## Configuration Sections

### Preprocessing

Controls text preprocessing behavior:

- `lowercase` (bool): Convert text to lowercase
- `remove_stopwords` (bool): Remove common stopwords
- `lemmatize` (bool): Apply lemmatization
- `extract_entities` (bool): Extract named entities
- `ngram_range` (list): Range of n-grams to extract [min, max]
- `stopwords_language` (str): Language for stopword list

### Indexing

Controls index building:

- `use_embeddings` (bool): Whether to build embedding index
- `embedding_model` (str): Sentence-transformers model name
- `bm25_k1` (float): BM25 term frequency saturation parameter (> 0)
- `bm25_b` (float): BM25 document length normalization (0-1)
- `entity_boost_factor` (float): Weight boost for named entities (≥ 1.0)

### Retrieval

Controls retrieval behavior:

- `default_strategy` (str): Default retrieval strategy
  - Options: `"boolean"`, `"tfidf"`, `"bm25"`, `"embedding"`, `"hybrid"`
- `top_k` (int): Number of results to return (> 0)
- `rerank_top_n` (int): Number of results to rerank (≥ top_k)

### Hybrid Weights

Controls hybrid ranking weights (must sum to 1.0):

- `alpha` (float): Weight for BM25 scores (0-1)
- `beta` (float): Weight for TF-IDF scores (0-1)
- `gamma` (float): Weight for embedding scores (0-1)

### Evaluation

Controls evaluation metrics:

- `metrics` (list): Metrics to compute
  - Options: `"precision"`, `"recall"`, `"ndcg"`, `"map"`
- `k_values` (list): k values for metrics (e.g., [5, 10, 20])

### Paths

Directory paths for data storage:

- `raw_data`: Raw article data
- `processed_data`: Preprocessed documents
- `indices`: Index files
- `models`: Downloaded models
- `results`: Evaluation results

### Logging

Logging configuration:

- `level` (str): Log level
  - Options: `"DEBUG"`, `"INFO"`, `"WARNING"`, `"ERROR"`, `"CRITICAL"`
- `format` (str): Log message format string

## Using the Configuration System

### Loading Configuration

```python
from src.config_loader import ConfigLoader

# Load default configuration
config = ConfigLoader()

# Load custom configuration file
config = ConfigLoader("path/to/custom_config.yaml")

# Skip validation (not recommended)
config = ConfigLoader(validate=False)
```

### Accessing Configuration Values

```python
# Get single value with dot notation
top_k = config.get('retrieval.top_k')

# Get with default value
custom_param = config.get('custom.param', default=10)

# Get entire section
preprocessing = config.get_section('preprocessing')
```

### Updating Configuration

```python
# Update single value
config.update('retrieval.top_k', 20)

# Update nested value
config.update('hybrid_weights.alpha', 0.5)

# Save updated configuration
config.save('path/to/output.yaml')
```

### Creating Custom Configuration

```python
# From dictionary
custom_config = {
    'preprocessing': {'lowercase': True},
    'indexing': {'bm25_k1': 2.0},
    'retrieval': {'top_k': 15, 'default_strategy': 'bm25', 'rerank_top_n': 20},
    'hybrid_weights': {'alpha': 0.5, 'beta': 0.3, 'gamma': 0.2}
}

config = ConfigLoader.from_dict(custom_config, validate=True)

# Create with defaults
config = ConfigLoader.create_default()

# Merge partial config with defaults
partial_config = {'retrieval': {'top_k': 25}}
config = ConfigLoader.from_dict(partial_config, validate=False)
config.merge_with_defaults()
```

## Validation Rules

The configuration system automatically validates:

1. **Type checking**: Ensures values are correct types (bool, int, float, str, list)
2. **Range checking**: Validates numeric ranges (e.g., BM25 b must be 0-1)
3. **Enum validation**: Checks string values against allowed options
4. **Constraint validation**: Enforces relationships (e.g., rerank_top_n ≥ top_k)
5. **Sum validation**: Ensures hybrid weights sum to 1.0 (±0.01 tolerance)
6. **Required sections**: Checks for required configuration sections

### Validation Examples

```python
# Valid configuration
valid_config = {
    'preprocessing': {},
    'indexing': {'bm25_k1': 1.5, 'bm25_b': 0.75},
    'retrieval': {'top_k': 10, 'default_strategy': 'hybrid', 'rerank_top_n': 20},
    'hybrid_weights': {'alpha': 0.4, 'beta': 0.3, 'gamma': 0.3}
}
config = ConfigLoader.from_dict(valid_config)  # ✓ Passes validation

# Invalid: BM25 k1 must be positive
invalid_config = {
    'preprocessing': {},
    'indexing': {'bm25_k1': -1.0},  # ✗ Invalid
    'retrieval': {'top_k': 10, 'default_strategy': 'hybrid', 'rerank_top_n': 20},
    'hybrid_weights': {'alpha': 0.4, 'beta': 0.3, 'gamma': 0.3}
}
config = ConfigLoader.from_dict(invalid_config)  # ✗ Raises ValueError

# Invalid: Hybrid weights don't sum to 1.0
invalid_config = {
    'preprocessing': {},
    'indexing': {},
    'retrieval': {'top_k': 10, 'default_strategy': 'hybrid', 'rerank_top_n': 20},
    'hybrid_weights': {'alpha': 0.5, 'beta': 0.5, 'gamma': 0.5}  # ✗ Sum = 1.5
}
config = ConfigLoader.from_dict(invalid_config)  # ✗ Raises ValueError
```

## Best Practices

1. **Use validation**: Always validate configuration unless you have a specific reason not to
2. **Start with defaults**: Begin with the default configuration and modify only what you need
3. **Document changes**: Add comments to custom configuration files explaining changes
4. **Test configurations**: Validate custom configurations before deploying
5. **Version control**: Keep configuration files in version control
6. **Environment-specific configs**: Create separate configs for development, testing, production

## Example: Custom Configuration for Research

```yaml
# research_config.yaml - Optimized for research experiments

preprocessing:
  lowercase: true
  remove_stopwords: true
  lemmatize: true
  extract_entities: true
  ngram_range: [1, 4]  # Include 4-grams for research
  stopwords_language: "english"

indexing:
  use_embeddings: true
  embedding_model: "all-mpnet-base-v2"  # Higher quality model
  bm25_k1: 2.0  # Experiment with different k1
  bm25_b: 0.75
  entity_boost_factor: 2.0  # Higher entity boost

retrieval:
  default_strategy: "hybrid"
  top_k: 20  # More results for analysis
  rerank_top_n: 50  # Rerank more candidates

hybrid_weights:
  alpha: 0.5  # Emphasize BM25
  beta: 0.2
  gamma: 0.3

evaluation:
  metrics: ["precision", "recall", "ndcg", "map"]
  k_values: [1, 3, 5, 10, 20, 50]  # More granular evaluation
```

## Troubleshooting

### Configuration file not found

```python
# Error: FileNotFoundError: Configuration file not found
# Solution: Provide full path or ensure file exists
config = ConfigLoader("config/my_config.yaml")
```

### Validation errors

```python
# Error: ValueError: Configuration validation failed
# Solution: Check error message for specific validation failures
try:
    config = ConfigLoader.from_dict(my_config)
except ValueError as e:
    print(e)  # Shows all validation errors
```

### Hybrid weights don't sum to 1.0

```python
# Error: Hybrid weights should sum to 1.0, got 1.1
# Solution: Adjust weights to sum to exactly 1.0
hybrid_weights = {
    'alpha': 0.4,
    'beta': 0.3,
    'gamma': 0.3  # 0.4 + 0.3 + 0.3 = 1.0 ✓
}
```

## API Reference

### ConfigLoader Class

#### Methods

- `__init__(config_path: str = None, validate: bool = True)`
  - Initialize configuration loader
  
- `get(key: str, default: Any = None) -> Any`
  - Get configuration value by key (supports dot notation)
  
- `get_section(section: str) -> Dict[str, Any]`
  - Get entire configuration section
  
- `get_all() -> Dict[str, Any]`
  - Get complete configuration dictionary
  
- `update(key: str, value: Any) -> None`
  - Update configuration value
  
- `save(output_path: str = None) -> None`
  - Save configuration to file
  
- `validate() -> List[str]`
  - Validate configuration (raises ValueError if invalid)
  
- `merge_with_defaults() -> None`
  - Merge current config with default values

#### Class Methods

- `from_dict(config_dict: Dict, validate: bool = True) -> ConfigLoader`
  - Create ConfigLoader from dictionary
  
- `create_default() -> ConfigLoader`
  - Create ConfigLoader with default configuration

## See Also

- [README.md](../README.md) - Main project documentation
- [examples/config_example.py](../examples/config_example.py) - Configuration examples
- [config/default_config.yaml](../config/default_config.yaml) - Default configuration
