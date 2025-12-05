# Enhanced Information Retrieval System - Complete Documentation

## Table of Contents

1. [System Overview](#system-overview)
2. [Installation & Setup](#installation--setup)
3. [Quick Start Guide](#quick-start-guide)
4. [System Architecture](#system-architecture)
5. [Core Components](#core-components)
6. [Using the Web Interface](#using-the-web-interface)
7. [Using the CLI](#using-the-cli)
8. [Retrieval Strategies](#retrieval-strategies)
9. [Working with Your Data](#working-with-your-data)
10. [Configuration](#configuration)
11. [API Reference](#api-reference)
12. [Troubleshooting](#troubleshooting)

---

## System Overview

The Enhanced Information Retrieval System is a comprehensive, locally-running search engine that implements multiple retrieval strategies to find relevant documents based on user queries.

### Key Features

- **5 Retrieval Strategies**: Boolean, TF-IDF, BM25, Embedding-based, and Hybrid
- **Query Processing**: Advanced tokenization, lemmatization, and entity extraction
- **Query Expansion**: Automatic synonym-based query expansion for better recall
- **Reranking**: Semantic similarity-based result refinement
- **Web Interface**: Interactive Streamlit-based UI with real-time configuration
- **CLI Interface**: Command-line tools for search and evaluation
- **Evaluation Framework**: Built-in metrics (Precision, Recall, F1, MAP, NDCG)
- **100% Local**: No external APIs required, runs entirely on your machine

### System Requirements

- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended for embedding models)
- 500MB disk space for models and indices
- Windows, macOS, or Linux

---

## Installation & Setup

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```


### Step 2: Download NLP Models

```bash
python download_nltk_data.py
python scripts/download_models.py
```

This downloads:
- NLTK data (punkt, stopwords, wordnet)
- spaCy English model (en_core_web_sm)
- Sentence transformers model (for embeddings)

### Step 3: Prepare Your Data

The system works with CSV files containing articles. Your CSV should have these columns:
- `Article` or `content`: The main text content
- `Heading` or `title`: Article title
- `Date` (optional): Publication date
- `NewsType` (optional): Category/type

### Step 4: Build Indices

```bash
python rebuild_with_user_data.py
```

This script will:
1. Load your CSV file
2. Preprocess all articles (tokenization, lemmatization, entity extraction)
3. Build search indices (Boolean, TF-IDF, BM25)
4. Save processed documents

**Note**: Building indices takes 2-5 minutes depending on the number of articles.

---

## Quick Start Guide

### Using the Web Interface (Recommended)

1. **Start the web interface**:
   ```bash
   python -m streamlit run src/web_interface.py
   ```

2. **Open your browser**: http://localhost:8501

3. **Load the system**:
   - Click "Load System" button in the left sidebar
   - Wait for "✅ System loaded successfully" message

4. **Search**:
   - Enter your query in the search box
   - Select a retrieval strategy (BM25 recommended)
   - Click "Search" button
   - View results with scores and snippets


### Using the CLI

```bash
# Basic search with BM25
python -m src.cli search "your query here" --strategy bm25

# Search with top 5 results
python -m src.cli search "machine learning" --strategy bm25 --top-k 5

# Boolean search
python -m src.cli search "python AND programming" --strategy boolean

# Hybrid search (combines all strategies)
python -m src.cli search "artificial intelligence" --strategy hybrid
```

---

## System Architecture

### High-Level Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Interfaces                       │
│  ┌──────────────────┐      ┌──────────────────┐        │
│  │  Web Interface   │      │   CLI Interface   │        │
│  │   (Streamlit)    │      │   (Argparse)      │        │
│  └──────────────────┘      └──────────────────┘        │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                  Query Processing Layer                  │
│  ┌──────────────────────────────────────────────────┐  │
│  │  Query Processor                                  │  │
│  │  - Tokenization  - Lemmatization  - Expansion    │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                  Retrieval Engine Layer                  │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐  │
│  │ Boolean  │ │  TF-IDF  │ │   BM25   │ │Embedding │  │
│  │  Index   │ │  Index   │ │  Index   │ │  Index   │  │
│  └──────────┘ └──────────┘ └──────────┘ └──────────┘  │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                   Ranking & Reranking                    │
│  ┌──────────────────┐      ┌──────────────────┐        │
│  │  Hybrid Ranker   │      │    Reranker      │        │
│  │  (Combines all)  │      │  (Semantic)      │        │
│  └──────────────────┘      └──────────────────┘        │
└─────────────────────────────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────┐
│                    Result Presentation                   │
│  - Ranked documents  - Relevance scores                 │
│  - Highlighted snippets  - Entity highlighting          │
└─────────────────────────────────────────────────────────┘
```


### Data Flow

1. **Ingestion**: CSV files → Article objects
2. **Preprocessing**: Articles → Tokens, Lemmas, Entities, N-grams
3. **Indexing**: Processed documents → Search indices (Boolean, TF-IDF, BM25, Embedding)
4. **Query Processing**: User query → Processed query (tokens, lemmas, entities)
5. **Retrieval**: Processed query → Candidate documents (using selected strategy)
6. **Ranking**: Candidate documents → Ranked results (by relevance score)
7. **Reranking** (optional): Ranked results → Refined results (semantic similarity)
8. **Presentation**: Results → User (with scores, snippets, highlighting)

---

## Core Components

### 1. Data Models (`src/models.py`)

**Article**: Represents a document
- `id`: Unique identifier
- `title`: Document title
- `content`: Main text content
- `metadata`: Additional information (date, category, etc.)
- `raw_text`: Original unprocessed text

**ProcessedDocument**: Preprocessed article
- `id`: Document identifier
- `tokens`: List of tokenized words
- `lemmas`: List of lemmatized tokens
- `entities`: Named entities (PERSON, ORG, LOC, etc.)
- `ngrams`: N-gram phrases (bigrams, trigrams)
- `original`: Reference to original Article

**ProcessedQuery**: Preprocessed query
- `original`: Original query string
- `tokens`: Tokenized query terms
- `lemmas`: Lemmatized query terms
- `entities`: Named entities in query
- `expanded_terms`: Additional terms from query expansion


### 2. Data Ingestion (`src/data_ingestion.py`)

**DataIngestion** class handles loading documents from various formats.

**Key Methods**:
- `load_articles(file_path, format='csv')`: Load articles from file
  - Supports CSV format
  - Automatically maps columns to Article fields
  - Handles missing data gracefully

**Usage**:
```python
from src.data_ingestion import DataIngestion

ingestion = DataIngestion()
articles = ingestion.load_articles('data/raw/articles.csv', format='csv')
```

### 3. Text Preprocessing (`src/text_preprocessing.py`)

**TextPreprocessor** class handles all text processing operations.

**Key Methods**:
- `preprocess(text)`: Complete preprocessing pipeline
  - Tokenization
  - Lowercasing
  - Stopword removal
  - Lemmatization
  - Returns list of processed tokens

- `extract_entities(text)`: Named entity recognition
  - Uses spaCy NLP model
  - Identifies PERSON, ORG, LOC, DATE, etc.
  - Returns list of Entity objects

- `extract_ngrams(tokens, n)`: Extract n-grams
  - Creates bigrams (n=2) or trigrams (n=3)
  - Useful for phrase matching

**Usage**:
```python
from src.text_preprocessing import TextPreprocessor

preprocessor = TextPreprocessor()
tokens = preprocessor.preprocess("Machine learning is amazing!")
# Returns: ['machine', 'learning', 'amazing']

entities = preprocessor.extract_entities("Apple Inc. is in California")
# Returns: [Entity(text='Apple Inc.', label='ORG'), Entity(text='California', label='LOC')]
```


### 4. Search Indices

#### Boolean Index (`src/boolean_index.py`)

Inverted index for exact term matching.

**Features**:
- Fast exact term lookup
- Supports AND, OR, NOT operations
- Memory efficient
- Persistence (save/load)

**Usage**:
```python
from src.boolean_index import BooleanIndex

index = BooleanIndex()
index.build(processed_documents)
index.save('data/indices/boolean_index.pkl')

# Search
results = index.search(['python', 'programming'], operator='AND')
```

#### TF-IDF Index (`src/tfidf_index.py`)

Term Frequency-Inverse Document Frequency ranking.

**Features**:
- Weights terms by frequency and rarity
- Scikit-learn TfidfVectorizer backend
- Cosine similarity scoring
- Efficient sparse matrix representation

**Usage**:
```python
from src.tfidf_index import TFIDFIndex

index = TFIDFIndex()
index.build(processed_documents)
results = index.search(['machine', 'learning'], k=10)
# Returns: [(doc_id, score), ...]
```

#### BM25 Index (`src/bm25_index.py`)

Best Match 25 probabilistic ranking function.

**Features**:
- State-of-the-art ranking algorithm
- Handles document length normalization
- Tunable parameters (k1, b)
- Better than TF-IDF for most queries

**Usage**:
```python
from src.bm25_index import BM25Index

index = BM25Index(k1=1.5, b=0.75)
index.build(processed_documents)
results = index.search(['artificial', 'intelligence'], k=10)
```


#### Embedding Index (`src/embedding_index.py`)

Semantic search using sentence embeddings.

**Features**:
- Understands meaning, not just keywords
- Uses sentence-transformers library
- Cosine similarity in embedding space
- Handles synonyms and paraphrases

**Usage**:
```python
from src.embedding_index import EmbeddingIndex

index = EmbeddingIndex(model_name='all-MiniLM-L6-v2')
index.build(processed_documents)
results = index.search("AI in healthcare", k=10)
```

**Note**: Requires downloading ~80MB model on first use.

### 5. Query Processor (`src/query_processor.py`)

**QueryProcessor** class handles query preprocessing and expansion.

**Key Methods**:
- `process(query)`: Basic query processing
  - Tokenization, lemmatization
  - Entity extraction
  - Returns ProcessedQuery object

- `process_and_expand(query, enable_expansion=True)`: Process with expansion
  - Adds synonyms using WordNet
  - Improves recall
  - Returns ProcessedQuery with expanded_terms

- `to_boolean(processed_query)`: Convert to Boolean query terms
- `to_bm25_terms(processed_query)`: Convert to BM25 query terms

**Usage**:
```python
from src.query_processor import QueryProcessor

processor = QueryProcessor(preprocessor, tfidf_index, embedding_index)
processed_query = processor.process_and_expand("machine learning", enable_expansion=True)
```


### 6. Retrieval Engine (`src/retrieval_engine.py`)

**RetrievalEngine** class coordinates all search indices.

**Key Methods**:
- `boolean_search(query_terms, operator='OR')`: Boolean retrieval
- `tfidf_search(query_terms, k=10)`: TF-IDF retrieval
- `bm25_search(query_terms, k=10)`: BM25 retrieval
- `embedding_search(query, k=10)`: Semantic retrieval

**Usage**:
```python
from src.retrieval_engine import RetrievalEngine

engine = RetrievalEngine(
    boolean_index=boolean_idx,
    tfidf_index=tfidf_idx,
    bm25_index=bm25_idx,
    embedding_index=embedding_idx
)

results = engine.bm25_search(['python', 'programming'], k=10)
```

### 7. Hybrid Ranker (`src/hybrid_ranker.py`)

**HybridRanker** combines multiple retrieval strategies.

**Features**:
- Weighted combination of BM25, TF-IDF, and Embedding scores
- Configurable weights (α, β, γ)
- Score normalization
- Reciprocal rank fusion

**Usage**:
```python
from src.hybrid_ranker import HybridRanker

ranker = HybridRanker(alpha=0.4, beta=0.3, gamma=0.3)
results = ranker.hybrid_search(
    bm25_results,
    tfidf_results,
    embedding_results,
    k=10
)
```

**Weight Guidelines**:
- α (BM25): 0.4 - Good for keyword relevance
- β (TF-IDF): 0.3 - Good for term importance
- γ (Embedding): 0.3 - Good for semantic meaning
- Sum should equal 1.0


### 8. Reranker (`src/reranker.py`)

**Reranker** refines results using semantic similarity.

**Features**:
- Semantic similarity scoring
- Query-document relevance
- Snippet generation with context
- Term and entity highlighting

**Key Methods**:
- `rerank(results, query_embedding, top_n=20)`: Rerank results
- `generate_snippet(text, query_terms, max_length=200)`: Create snippet
- `highlight_terms(snippet, query_terms, entities)`: Add highlighting

**Usage**:
```python
from src.reranker import Reranker

reranker = Reranker(embedding_index, documents)
query_embedding = embedding_index.encode_query("machine learning")
refined_results = reranker.rerank(results, query_embedding, top_n=20)
```

### 9. Configuration (`src/config_loader.py`)

**ConfigLoader** manages system configuration.

**Configuration File** (`config/default_config.yaml`):
```yaml
preprocessing:
  remove_stopwords: true
  lemmatize: true
  min_token_length: 2

indexing:
  bm25_k1: 1.5
  bm25_b: 0.75
  embedding_model: "all-MiniLM-L6-v2"

hybrid_weights:
  alpha: 0.4  # BM25
  beta: 0.3   # TF-IDF
  gamma: 0.3  # Embedding

query_expansion:
  enabled: false
  max_synonyms: 3
```

**Usage**:
```python
from src.config_loader import ConfigLoader

config = ConfigLoader('config/default_config.yaml')
k1 = config.get('indexing.bm25_k1', 1.5)
```


---

## Using the Web Interface

### Starting the Interface

```bash
python -m streamlit run src/web_interface.py
```

The interface will open at http://localhost:8501

### Interface Layout

**Sidebar (Left)**:
- System Setup section
- Configuration options
- Retrieval strategy selection
- Search parameters
- Hybrid weight sliders

**Main Area (Center)**:
- Search query input
- Search button
- Results display with scores and snippets

### Step-by-Step Usage

1. **Load System**:
   - Click "Load System" button in sidebar
   - Wait for success message
   - System info will appear (document count)

2. **Select Strategy**:
   - Choose from dropdown: Boolean, TF-IDF, BM25, Embedding, Hybrid
   - **Recommended**: Start with BM25

3. **Configure Parameters**:
   - **Top K Results**: Number of results to show (1-50)
   - **Query Expansion**: Enable to add synonyms
   - **Reranking**: Enable for semantic refinement

4. **Adjust Hybrid Weights** (if using Hybrid):
   - α (BM25 Weight): 0.0 - 1.0
   - β (TF-IDF Weight): 0.0 - 1.0
   - γ (Embedding Weight): 0.0 - 1.0
   - Weights should sum to 1.0

5. **Search**:
   - Enter query in search box
   - Click "Search" button
   - View results with scores

6. **Explore Results**:
   - See relevance scores
   - Read highlighted snippets
   - Expand to view full content
   - Check metadata


### Web Interface Features

**Real-time Configuration**:
- Change strategies without restarting
- Adjust weights dynamically
- Toggle features on/off

**Rich Results Display**:
- Relevance scores (0.0 - 1.0)
- Highlighted query terms
- Entity highlighting
- Expandable full content
- Metadata display

**Performance Metrics**:
- Search time display
- Result count
- System status indicators

---

## Using the CLI

### Basic Commands

**Search**:
```bash
python -m src.cli search "your query" --strategy bm25 --top-k 10
```

**Ingest Data**:
```bash
python -m src.cli ingest data/raw/articles.csv
```

**Build Indices**:
```bash
python -m src.cli index
```

**Evaluate System**:
```bash
python -m src.cli evaluate --queries queries.json --relevance relevance.json
```

### Search Options

```bash
python -m src.cli search "query" [OPTIONS]

Options:
  --strategy TEXT     Retrieval strategy: boolean, tfidf, bm25, embedding, hybrid
  --top-k INTEGER     Number of results to return (default: 10)
  --expand            Enable query expansion
  --rerank            Enable reranking
  --output TEXT       Output format: text, json (default: text)
```

### Examples

**Basic BM25 search**:
```bash
python -m src.cli search "machine learning" --strategy bm25
```

**Hybrid search with expansion**:
```bash
python -m src.cli search "artificial intelligence" --strategy hybrid --expand --top-k 5
```

**Boolean search**:
```bash
python -m src.cli search "python AND programming" --strategy boolean
```

**JSON output**:
```bash
python -m src.cli search "data science" --strategy bm25 --output json > results.json
```


---

## Retrieval Strategies

### 1. Boolean Search

**How it works**:
- Exact term matching
- Supports AND, OR, NOT operators
- No ranking (all results equally relevant)

**Best for**:
- Precise queries with specific terms
- Known-item search
- Filtering by exact keywords

**Example queries**:
- `python AND programming`
- `machine OR learning`
- `data NOT science`

**Pros**:
- Very fast
- Predictable results
- No false positives

**Cons**:
- No ranking
- Requires exact terms
- Poor recall

### 2. TF-IDF Search

**How it works**:
- Ranks by term frequency and document frequency
- Common terms get lower weight
- Rare terms get higher weight

**Best for**:
- Keyword-based search
- Document similarity
- General queries

**Example queries**:
- `machine learning algorithms`
- `python web development`
- `data analysis techniques`

**Pros**:
- Good ranking
- Fast computation
- Well-understood

**Cons**:
- Ignores term order
- No semantic understanding
- Sensitive to vocabulary mismatch


### 3. BM25 Search (Recommended)

**How it works**:
- Probabilistic ranking function
- Considers term frequency, document frequency, and document length
- State-of-the-art for keyword search

**Best for**:
- General-purpose search
- Most queries
- Production systems

**Example queries**:
- `artificial intelligence applications`
- `python programming best practices`
- `machine learning in healthcare`

**Pros**:
- Excellent ranking quality
- Handles document length well
- Industry standard
- Fast

**Cons**:
- Still keyword-based
- No semantic understanding

**Parameters**:
- `k1` (1.5): Term frequency saturation
- `b` (0.75): Document length normalization

### 4. Embedding Search

**How it works**:
- Converts text to dense vectors
- Semantic similarity in embedding space
- Understands meaning, not just keywords

**Best for**:
- Semantic search
- Paraphrase matching
- Conceptual queries

**Example queries**:
- `how to learn programming` (matches "programming tutorials")
- `AI in medicine` (matches "artificial intelligence healthcare")
- `web development frameworks` (matches "Django", "Flask", "React")

**Pros**:
- Semantic understanding
- Handles synonyms
- Robust to vocabulary mismatch

**Cons**:
- Slower than keyword methods
- Requires model download (~80MB)
- May return conceptually similar but not relevant results


### 5. Hybrid Search (Best Overall)

**How it works**:
- Combines BM25, TF-IDF, and Embedding scores
- Weighted combination with configurable weights
- Gets benefits of all strategies

**Best for**:
- Maximum accuracy
- Production systems
- When you want the best results

**Example queries**:
- Any query type works well
- Especially good for ambiguous queries

**Pros**:
- Best overall accuracy
- Combines keyword and semantic search
- Configurable weights

**Cons**:
- Slower (runs multiple strategies)
- Requires embedding index
- More complex

**Weight Configuration**:
```python
alpha = 0.4  # BM25 weight (keyword relevance)
beta = 0.3   # TF-IDF weight (term importance)
gamma = 0.3  # Embedding weight (semantic meaning)
```

### Strategy Comparison Table

| Strategy  | Speed | Accuracy | Semantic | Use Case |
|-----------|-------|----------|----------|----------|
| Boolean   | ⚡⚡⚡ | ⭐⭐ | ❌ | Exact matching |
| TF-IDF    | ⚡⚡ | ⭐⭐⭐ | ❌ | Keyword search |
| BM25      | ⚡⚡ | ⭐⭐⭐⭐ | ❌ | General search |
| Embedding | ⚡ | ⭐⭐⭐⭐ | ✅ | Semantic search |
| Hybrid    | ⚡ | ⭐⭐⭐⭐⭐ | ✅ | Best overall |

---

## Working with Your Data

### Data Format

Your CSV file should have these columns:

**Required**:
- `Article` or `content`: Main text content
- `Heading` or `title`: Article title

**Optional**:
- `Date`: Publication date
- `NewsType`: Category or type
- Any other metadata columns


### Example CSV Format

```csv
Article,Date,Heading,NewsType
"Python is a high-level programming language...",2024-01-15,"Python Programming",Technology
"Machine learning is a subset of AI...",2024-01-16,"ML Basics",Technology
"Data science combines statistics...",2024-01-17,"Data Science Intro",Technology
```

### Building Indices for Your Data

**Step 1**: Update the CSV path in `rebuild_with_user_data.py`:
```python
csv_path = r"D:\path\to\your\Articles.csv"
```

**Step 2**: Run the script:
```bash
python rebuild_with_user_data.py
```

**Step 3**: Wait for completion (2-5 minutes):
```
[1/6] Loading articles from CSV...
✓ Loaded 100 articles

[2/6] Saving ingested articles...
✓ Saved 100 articles

[3/6] Preprocessing articles...
✓ Preprocessed 100 articles

[4/6] Saving processed documents...
✓ Saved to data/indices/processed_documents.json

[5/6] Building search indices...
  ✓ Boolean index
  ✓ TF-IDF index
  ✓ BM25 index

[6/6] Complete!
✓ Successfully indexed 100 articles
```

**Step 4**: Refresh web interface and click "Load System"

### Data Quality Tips

**Good Data**:
- Multiple unique articles (50+ recommended)
- Diverse content
- Clear, well-written text
- Reasonable length (100-5000 words)

**Avoid**:
- Duplicate articles
- Very short articles (<50 words)
- Non-English text (unless using appropriate models)
- Heavily formatted text (HTML, markdown)


---

## Configuration

### Configuration File Structure

`config/default_config.yaml`:

```yaml
# Text Preprocessing Settings
preprocessing:
  remove_stopwords: true      # Remove common words (the, is, at, etc.)
  lemmatize: true             # Convert words to base form (running → run)
  min_token_length: 2         # Minimum word length to keep
  max_token_length: 50        # Maximum word length to keep

# Indexing Settings
indexing:
  bm25_k1: 1.5               # BM25 term frequency saturation (1.2-2.0)
  bm25_b: 0.75               # BM25 length normalization (0.0-1.0)
  embedding_model: "all-MiniLM-L6-v2"  # Sentence transformer model
  embedding_batch_size: 32    # Batch size for encoding

# Hybrid Ranking Weights
hybrid_weights:
  alpha: 0.4                  # BM25 weight
  beta: 0.3                   # TF-IDF weight
  gamma: 0.3                  # Embedding weight

# Query Expansion Settings
query_expansion:
  enabled: false              # Enable automatic query expansion
  max_synonyms: 3             # Maximum synonyms per term
  min_similarity: 0.7         # Minimum similarity threshold

# Reranking Settings
reranking:
  enabled: true               # Enable semantic reranking
  top_n: 20                   # Number of results to rerank

# Evaluation Settings
evaluation:
  metrics:
    - precision
    - recall
    - f1
    - map
    - ndcg
  k_values: [1, 5, 10, 20]   # K values for metrics
```

### Tuning Parameters

**BM25 Parameters**:
- `k1`: Controls term frequency saturation
  - Lower (1.2): Less emphasis on term frequency
  - Higher (2.0): More emphasis on term frequency
  - Default: 1.5

- `b`: Controls document length normalization
  - 0.0: No normalization
  - 1.0: Full normalization
  - Default: 0.75

**Hybrid Weights**:
- Adjust based on your data and queries
- More keyword-focused: Increase α (BM25)
- More semantic: Increase γ (Embedding)
- Balanced: Keep default (0.4, 0.3, 0.3)


---

## API Reference

### Python API Usage

#### Basic Search Example

```python
from src.data_ingestion import DataIngestion
from src.text_preprocessing import TextPreprocessor
from src.boolean_index import BooleanIndex
from src.tfidf_index import TFIDFIndex
from src.bm25_index import BM25Index
from src.retrieval_engine import RetrievalEngine
from src.query_processor import QueryProcessor

# 1. Load and preprocess documents
ingestion = DataIngestion()
articles = ingestion.load_articles('data/raw/articles.csv')

preprocessor = TextPreprocessor()
processed_docs = []
for article in articles:
    tokens = preprocessor.preprocess(article.content)
    entities = preprocessor.extract_entities(article.content)
    from src.models import ProcessedDocument
    doc = ProcessedDocument(
        id=article.id,
        tokens=tokens,
        lemmas=tokens,
        entities=entities,
        ngrams=[],
        original=article
    )
    processed_docs.append(doc)

# 2. Build indices
boolean_idx = BooleanIndex()
boolean_idx.build(processed_docs)

tfidf_idx = TFIDFIndex()
tfidf_idx.build(processed_docs)

bm25_idx = BM25Index()
bm25_idx.build(processed_docs)

# 3. Create retrieval engine
engine = RetrievalEngine(
    boolean_index=boolean_idx,
    tfidf_index=tfidf_idx,
    bm25_index=bm25_idx
)

# 4. Process query and search
query_processor = QueryProcessor(preprocessor, tfidf_idx, None)
processed_query = query_processor.process("machine learning")

# 5. Execute search
results = engine.bm25_search(processed_query.lemmas, k=10)

# 6. Display results
for doc_id, score in results:
    doc = processed_docs[doc_id]
    print(f"Score: {score:.4f}")
    print(f"Title: {doc.original.title}")
    print(f"Content: {doc.original.content[:200]}...")
    print()
```


#### Hybrid Search Example

```python
from src.hybrid_ranker import HybridRanker
from src.embedding_index import EmbeddingIndex

# Build embedding index
embedding_idx = EmbeddingIndex()
embedding_idx.build(processed_docs)

# Update retrieval engine
engine = RetrievalEngine(
    boolean_index=boolean_idx,
    tfidf_index=tfidf_idx,
    bm25_index=bm25_idx,
    embedding_index=embedding_idx
)

# Get results from each strategy
query = "artificial intelligence"
bm25_results = engine.bm25_search(['artificial', 'intelligence'], k=20)
tfidf_results = engine.tfidf_search(['artificial', 'intelligence'], k=20)
embedding_results = engine.embedding_search(query, k=20)

# Combine with hybrid ranker
ranker = HybridRanker(alpha=0.4, beta=0.3, gamma=0.3)
hybrid_results = ranker.hybrid_search(
    bm25_results,
    tfidf_results,
    embedding_results,
    k=10
)

# Display results
for doc_id, score in hybrid_results:
    print(f"Doc {doc_id}: {score:.4f}")
```

#### Reranking Example

```python
from src.reranker import Reranker

# Create reranker
documents = {doc.id: doc for doc in processed_docs}
reranker = Reranker(embedding_idx, documents)

# Get initial results
results = engine.bm25_search(['machine', 'learning'], k=50)

# Rerank
query_embedding = embedding_idx.encode_query("machine learning")
refined_results = reranker.rerank(results, query_embedding, top_n=10)

# Generate snippets
for doc_id, score in refined_results:
    doc = documents[doc_id]
    snippet = reranker.generate_snippet(
        doc.original.content,
        ['machine', 'learning'],
        max_length=200
    )
    print(f"Score: {score:.4f}")
    print(f"Snippet: {snippet}")
    print()
```


---

## Troubleshooting

### Common Issues and Solutions

#### 1. "Processed documents file not found"

**Problem**: Web interface can't find the processed documents.

**Solution**:
```bash
python rebuild_with_user_data.py
```
Then refresh browser and click "Load System".

#### 2. "Embedding index not initialized"

**Problem**: Trying to use Embedding or Hybrid strategy without embedding index.

**Solution**:
- Use BM25, TF-IDF, or Boolean strategy instead
- Or build embedding index by running `rebuild_with_user_data.py`

#### 3. "Module not found" errors

**Problem**: Missing dependencies.

**Solution**:
```bash
pip install -r requirements.txt
python download_nltk_data.py
python scripts/download_models.py
```

#### 4. Search returns no results

**Possible causes**:
- Query terms not in documents
- Too restrictive Boolean query
- Stopwords removed

**Solutions**:
- Try different query terms
- Use BM25 or TF-IDF instead of Boolean
- Enable query expansion
- Check if documents are loaded (see document count in sidebar)

#### 5. Slow search performance

**Possible causes**:
- Large document collection
- Embedding search is slower
- Hybrid search runs multiple strategies

**Solutions**:
- Use BM25 for faster results
- Reduce top_k parameter
- Disable reranking
- Build indices on SSD


#### 6. Web interface won't start

**Problem**: Streamlit fails to start.

**Solution**:
```bash
# Check if port is in use
netstat -ano | findstr :8501

# Kill process if needed (Windows)
taskkill /PID <process_id> /F

# Start on different port
python -m streamlit run src/web_interface.py --server.port 8502
```

#### 7. Out of memory errors

**Problem**: System runs out of RAM.

**Possible causes**:
- Too many documents
- Embedding model too large
- Multiple indices in memory

**Solutions**:
- Reduce document collection size
- Use smaller embedding model
- Close other applications
- Increase system RAM

#### 8. spaCy model not found

**Problem**: `Can't find model 'en_core_web_sm'`

**Solution**:
```bash
python -m spacy download en_core_web_sm
```

#### 9. NLTK data not found

**Problem**: `Resource 'punkt' not found`

**Solution**:
```bash
python download_nltk_data.py
```

Or manually:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
```

#### 10. CSV encoding errors

**Problem**: `UnicodeDecodeError` when loading CSV.

**Solution**:
- Save CSV as UTF-8 encoding
- Or modify `data_ingestion.py` to specify encoding:
```python
df = pd.read_csv(file_path, encoding='utf-8')
# or
df = pd.read_csv(file_path, encoding='latin-1')
```


---

## Performance Optimization

### Index Building

**Faster indexing**:
- Use SSD for data storage
- Reduce preprocessing (disable entity extraction if not needed)
- Process in batches
- Use multiprocessing for large collections

### Search Performance

**Faster search**:
- Use BM25 instead of Embedding for speed
- Reduce top_k parameter
- Disable reranking
- Cache frequently used queries

### Memory Usage

**Reduce memory**:
- Use smaller embedding model
- Build indices separately
- Clear unused indices
- Process documents in batches

---

## Best Practices

### Query Writing

**Good queries**:
- `machine learning algorithms` (specific, clear)
- `python web development frameworks` (descriptive)
- `artificial intelligence healthcare applications` (detailed)

**Poor queries**:
- `ml` (too short, ambiguous)
- `the best way to learn` (too vague)
- `asdfgh` (nonsense)

### Strategy Selection

**Use Boolean when**:
- You need exact matches
- You know specific terms
- Speed is critical

**Use BM25 when**:
- General-purpose search
- Good balance of speed and accuracy
- Default choice

**Use Embedding when**:
- Semantic understanding needed
- Handling paraphrases
- Conceptual queries

**Use Hybrid when**:
- Maximum accuracy needed
- Production systems
- You have time for slower search


### Data Preparation

**Before indexing**:
1. Clean your data (remove duplicates, fix encoding)
2. Ensure consistent format
3. Verify column names match expected format
4. Check for empty or very short articles
5. Remove HTML/markdown if present

**After indexing**:
1. Test with sample queries
2. Verify result quality
3. Adjust configuration if needed
4. Save indices for reuse

---

## File Structure

```
IR_Assignment/
├── src/                          # Source code
│   ├── models.py                 # Data models
│   ├── data_ingestion.py         # Data loading
│   ├── text_preprocessing.py     # Text processing
│   ├── boolean_index.py          # Boolean search
│   ├── tfidf_index.py            # TF-IDF search
│   ├── bm25_index.py             # BM25 search
│   ├── embedding_index.py        # Semantic search
│   ├── query_processor.py        # Query processing
│   ├── retrieval_engine.py       # Search coordination
│   ├── hybrid_ranker.py          # Hybrid ranking
│   ├── reranker.py               # Result reranking
│   ├── evaluator.py              # Evaluation metrics
│   ├── config_loader.py          # Configuration
│   ├── web_interface.py          # Web UI
│   ├── cli.py                    # Command-line interface
│   └── ir_pipeline.py            # Complete pipeline
│
├── config/                       # Configuration files
│   └── default_config.yaml       # Default settings
│
├── data/                         # Data directory
│   ├── raw/                      # Raw CSV files
│   ├── processed/                # Processed documents
│   └── indices/                  # Search indices
│
├── docs/                         # Additional documentation
│   ├── CLI_USAGE.md              # CLI guide
│   ├── WEB_INTERFACE_USAGE.md    # Web UI guide
│   └── CONFIGURATION.md          # Config guide
│
├── scripts/                      # Utility scripts
│   ├── create_sample_data.py     # Generate sample data
│   └── download_models.py        # Download NLP models
│
├── tests/                        # Test suite
│   └── test_*.py                 # Unit tests
│
├── rebuild_with_user_data.py     # Index building script
├── download_nltk_data.py         # NLTK data downloader
├── requirements.txt              # Python dependencies
├── README.md                     # Project overview
├── INSTALL.md                    # Installation guide
└── DOCUMENTATION.md              # This file
```


---

## Frequently Asked Questions

### General Questions

**Q: Do I need an internet connection?**
A: Only for initial setup (downloading models). After that, everything runs locally.

**Q: Can I use this with non-English text?**
A: You'll need to change the spaCy model and NLTK resources to your language.

**Q: How many documents can the system handle?**
A: Tested with up to 10,000 documents. Performance depends on your hardware.

**Q: Can I deploy this as a web service?**
A: Yes, but you'll need to add authentication and optimize for production use.

### Technical Questions

**Q: Which retrieval strategy is best?**
A: BM25 for general use, Hybrid for maximum accuracy, Boolean for exact matching.

**Q: How do I improve search accuracy?**
A: Use Hybrid strategy, enable query expansion, tune hybrid weights, add more documents.

**Q: Why is embedding search slow?**
A: It computes semantic similarity for all documents. Use BM25 for faster results.

**Q: Can I use a different embedding model?**
A: Yes, change `embedding_model` in config to any sentence-transformers model.

**Q: How do I add new retrieval strategies?**
A: Implement a new index class following the existing pattern, add to retrieval engine.

### Data Questions

**Q: What CSV format is required?**
A: Columns: Article/content (required), Heading/title (required), Date (optional), NewsType (optional).

**Q: Can I use JSON or other formats?**
A: Modify `data_ingestion.py` to support additional formats.

**Q: How do I handle duplicate articles?**
A: The system will index all articles. Remove duplicates before indexing for better results.

**Q: What if my articles are very long?**
A: The system handles long documents well. BM25 includes length normalization.


---

## Advanced Topics

### Custom Preprocessing

Modify `TextPreprocessor` to add custom preprocessing:

```python
class CustomPreprocessor(TextPreprocessor):
    def preprocess(self, text):
        # Add custom preprocessing
        text = self.remove_urls(text)
        text = self.remove_emails(text)
        
        # Call parent preprocessing
        tokens = super().preprocess(text)
        
        # Add custom filtering
        tokens = [t for t in tokens if len(t) > 2]
        
        return tokens
    
    def remove_urls(self, text):
        import re
        return re.sub(r'http\S+', '', text)
    
    def remove_emails(self, text):
        import re
        return re.sub(r'\S+@\S+', '', text)
```

### Custom Ranking

Implement custom ranking function:

```python
class CustomRanker:
    def rank(self, results, boost_recent=True):
        """Custom ranking with recency boost."""
        ranked = []
        for doc_id, score in results:
            doc = self.documents[doc_id]
            
            # Boost recent documents
            if boost_recent and 'date' in doc.original.metadata:
                date = doc.original.metadata['date']
                recency_score = self.calculate_recency(date)
                score = score * (1 + recency_score)
            
            ranked.append((doc_id, score))
        
        # Sort by score
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked
```

### Batch Processing

Process large document collections in batches:

```python
def build_indices_batch(articles, batch_size=100):
    """Build indices in batches to save memory."""
    boolean_idx = BooleanIndex()
    tfidf_idx = TFIDFIndex()
    bm25_idx = BM25Index()
    
    for i in range(0, len(articles), batch_size):
        batch = articles[i:i+batch_size]
        
        # Process batch
        processed_batch = preprocess_batch(batch)
        
        # Update indices
        boolean_idx.add_documents(processed_batch)
        tfidf_idx.add_documents(processed_batch)
        bm25_idx.add_documents(processed_batch)
        
        print(f"Processed {i+len(batch)}/{len(articles)} articles")
    
    return boolean_idx, tfidf_idx, bm25_idx
```


### Evaluation

Evaluate system performance with ground truth:

```python
from src.evaluator import Evaluator

# Prepare evaluation data
queries = {
    'q1': 'machine learning',
    'q2': 'python programming',
    'q3': 'data science'
}

relevance = {
    'q1': [1, 5, 10],  # Relevant document IDs
    'q2': [2, 3, 7],
    'q3': [4, 8, 9]
}

# Create evaluator
evaluator = Evaluator()

# Evaluate strategy
results = {}
for qid, query in queries.items():
    search_results = engine.bm25_search(query.split(), k=10)
    results[qid] = [doc_id for doc_id, _ in search_results]

# Calculate metrics
metrics = evaluator.evaluate(results, relevance, k_values=[1, 5, 10])

print(f"Precision@10: {metrics['precision@10']:.4f}")
print(f"Recall@10: {metrics['recall@10']:.4f}")
print(f"F1@10: {metrics['f1@10']:.4f}")
print(f"MAP: {metrics['map']:.4f}")
print(f"NDCG@10: {metrics['ndcg@10']:.4f}")
```

---

## Support and Resources

### Documentation Files

- `README.md`: Project overview and quick start
- `INSTALL.md`: Detailed installation instructions
- `DOCUMENTATION.md`: This comprehensive guide (you are here)
- `docs/CLI_USAGE.md`: CLI command reference
- `docs/WEB_INTERFACE_USAGE.md`: Web interface guide
- `docs/CONFIGURATION.md`: Configuration options

### Getting Help

1. Check this documentation first
2. Review the troubleshooting section
3. Check the examples in `examples/` directory
4. Review the test files in `tests/` for usage examples

### System Information

- **Version**: 1.0.0
- **Python**: 3.8+
- **License**: MIT
- **Dependencies**: See `requirements.txt`


---

## Quick Reference

### Essential Commands

```bash
# Start web interface
python -m streamlit run src/web_interface.py

# Build indices for your data
python rebuild_with_user_data.py

# Search via CLI
python -m src.cli search "query" --strategy bm25

# Download models
python download_nltk_data.py
python scripts/download_models.py
```

### Key Files to Modify

- `rebuild_with_user_data.py`: Update CSV path for your data
- `config/default_config.yaml`: Adjust system settings
- `src/text_preprocessing.py`: Customize preprocessing
- `src/config_loader.py`: Add new configuration options

### Important Directories

- `data/raw/`: Place your CSV files here
- `data/indices/`: Search indices stored here
- `data/processed/`: Processed documents stored here
- `config/`: Configuration files

### Default Ports

- Web Interface: http://localhost:8501
- Alternative: http://localhost:8502 (if 8501 is busy)

---

## Conclusion

This Enhanced Information Retrieval System provides a complete, production-ready search solution that runs entirely on your local machine. With multiple retrieval strategies, semantic search capabilities, and both web and CLI interfaces, it's suitable for a wide range of applications from personal document search to research projects.

**Key Takeaways**:
- Use **BM25** for general-purpose search (best balance)
- Use **Hybrid** for maximum accuracy (when speed is less critical)
- Use **Boolean** for exact matching (fastest)
- Enable **query expansion** for better recall
- Enable **reranking** for better precision
- Tune **hybrid weights** based on your data and queries

**Next Steps**:
1. Build indices for your data: `python rebuild_with_user_data.py`
2. Start the web interface: `python -m streamlit run src/web_interface.py`
3. Open http://localhost:8501 and start searching!

Happy searching! 🔍
