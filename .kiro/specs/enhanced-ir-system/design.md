# Design Document

## Overview

The Enhanced Information Retrieval System is a local, reproducible search engine for news articles that combines traditional keyword-based retrieval with modern semantic techniques. The system architecture follows a pipeline design where data flows through ingestion, preprocessing, indexing, query processing, retrieval, hybrid ranking, and reranking stages before presenting results to users.

The system is designed to be:
- **Local-first**: All processing occurs locally without external API dependencies
- **Multi-strategy**: Supports Boolean, TF-IDF, BM25, and embedding-based retrieval
- **Hybrid**: Combines multiple retrieval strategies for improved accuracy
- **Evaluable**: Includes comprehensive metrics for performance assessment
- **Extensible**: Modular design allows easy addition of new retrieval strategies

## Architecture

The system follows a modular pipeline architecture with the following components:

```
┌─────────────────┐
│  Data Ingestion │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Preprocessing  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│    Indexing     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐      ┌──────────────┐
│ Query Processor │◄─────┤ User Query   │
└────────┬────────┘      └──────────────┘
         │
         ▼
┌─────────────────┐
│    Retrieval    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Hybrid Ranking  │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│   Reranking     │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Results Display │
└─────────────────┘
```

### Component Interactions

1. **Offline Phase** (Indexing): Data Ingestion → Preprocessing → Indexing
2. **Online Phase** (Query Time): Query Input → Query Processing → Retrieval → Hybrid Ranking → Reranking → Display

## Components and Interfaces

### 1. Data Ingestion Module

**Purpose**: Load and validate news articles from local files.

**Interface**:
```python
class DataIngestion:
    def load_articles(file_path: str, format: str) -> List[Article]
    def validate_article(article: Article) -> bool
    def remove_duplicates(articles: List[Article]) -> List[Article]
    def save_raw_data(articles: List[Article], output_path: str) -> None
```

**Key Responsibilities**:
- Parse CSV/JSON files
- Handle missing values and malformed data
- Detect and remove duplicates using content hashing
- Store raw data for reproducibility

### 2. Text Preprocessing Module

**Purpose**: Normalize and enrich text for consistent processing.

**Interface**:
```python
class TextPreprocessor:
    def preprocess(text: str) -> ProcessedText
    def lowercase(text: str) -> str
    def remove_punctuation(text: str) -> str
    def tokenize(text: str) -> List[str]
    def remove_stopwords(tokens: List[str]) -> List[str]
    def lemmatize(tokens: List[str]) -> List[str]
    def extract_entities(text: str) -> List[Entity]
    def extract_ngrams(tokens: List[str], n: int) -> List[str]
```

**Key Responsibilities**:
- Apply text normalization pipeline
- Extract named entities using spaCy or similar NER library
- Generate n-grams (bigrams, trigrams) for phrase matching
- Maintain consistency between document and query preprocessing

### 3. Indexing Module

**Purpose**: Build efficient data structures for retrieval.

**Interface**:
```python
class BooleanIndex:
    def build(documents: List[ProcessedDocument]) -> None
    def search(query_terms: List[str], operator: str) -> Set[int]

class TFIDFIndex:
    def build(documents: List[ProcessedDocument]) -> None
    def get_vector(doc_id: int) -> np.ndarray
    def compute_similarity(query_vector: np.ndarray, doc_id: int) -> float

class BM25Index:
    def build(documents: List[ProcessedDocument]) -> None
    def score(query_terms: List[str], doc_id: int) -> float
    
class EmbeddingIndex:
    def build(documents: List[ProcessedDocument], model_name: str) -> None
    def add_embeddings(embeddings: np.ndarray, doc_ids: List[int]) -> None
    def search(query_embedding: np.ndarray, k: int) -> List[Tuple[int, float]]
```

**Key Responsibilities**:
- Build inverted index for Boolean retrieval
- Compute TF-IDF weights with entity boosting
- Store BM25 statistics (term frequencies, document lengths)
- Generate and store embeddings using sentence-transformers
- Use FAISS for efficient similarity search

### 4. Query Processing Module

**Purpose**: Transform user queries into retrieval-ready representations.

**Interface**:
```python
class QueryProcessor:
    def process_query(query: str) -> ProcessedQuery
    def expand_query(query_terms: List[str]) -> List[str]
    def to_boolean(query: ProcessedQuery) -> BooleanQuery
    def to_tfidf_vector(query: ProcessedQuery) -> np.ndarray
    def to_bm25_terms(query: ProcessedQuery) -> List[str]
    def to_embedding(query: ProcessedQuery) -> np.ndarray
```

**Key Responsibilities**:
- Apply same preprocessing as documents
- Expand queries using synonym dictionaries (WordNet)
- Convert queries to multiple representations
- Extract entities from queries for boosting

### 5. Retrieval Module

**Purpose**: Execute retrieval strategies and compute relevance scores.

**Interface**:
```python
class RetrievalEngine:
    def boolean_search(query: BooleanQuery) -> List[int]
    def tfidf_search(query_vector: np.ndarray, k: int) -> List[Tuple[int, float]]
    def bm25_search(query_terms: List[str], k: int) -> List[Tuple[int, float]]
    def embedding_search(query_embedding: np.ndarray, k: int) -> List[Tuple[int, float]]
```

**Key Responsibilities**:
- Execute Boolean logic (AND, OR, NOT)
- Compute cosine similarity for TF-IDF
- Calculate BM25 scores with tuned parameters (k1=1.5, b=0.75)
- Perform dense vector similarity search

### 6. Hybrid Ranking Module

**Purpose**: Combine multiple retrieval scores for improved relevance.

**Interface**:
```python
class HybridRanker:
    def __init__(alpha: float, beta: float, gamma: float)
    def normalize_scores(scores: List[float]) -> List[float]
    def combine_scores(bm25_scores: Dict, tfidf_scores: Dict, 
                      embedding_scores: Dict) -> Dict[int, float]
    def rank(combined_scores: Dict[int, float], k: int) -> List[int]
```

**Key Responsibilities**:
- Normalize scores from different strategies to [0, 1]
- Apply weighted combination: `final_score = α*BM25 + β*TF-IDF + γ*Embedding`
- Return top-k documents by combined score

### 7. Reranking Module

**Purpose**: Refine top results using semantic similarity.

**Interface**:
```python
class Reranker:
    def rerank(initial_results: List[int], query_embedding: np.ndarray, 
               top_n: int) -> List[int]
    def highlight_terms(text: str, query_terms: List[str], 
                       entities: List[Entity]) -> str
    def generate_snippet(text: str, query_terms: List[str], 
                        max_length: int) -> str
```

**Key Responsibilities**:
- Apply cross-encoder or embedding-based reranking to top-N results
- Generate contextual snippets around query terms
- Highlight query terms and named entities in results

### 8. Evaluation Module

**Purpose**: Measure system effectiveness and efficiency.

**Interface**:
```python
class Evaluator:
    def precision_at_k(retrieved: List[int], relevant: Set[int], k: int) -> float
    def recall_at_k(retrieved: List[int], relevant: Set[int], k: int) -> float
    def ndcg_at_k(retrieved: List[int], relevance_scores: Dict[int, float], 
                  k: int) -> float
    def mean_average_precision(results: List[List[int]], 
                              relevant_sets: List[Set[int]]) -> float
    def measure_query_time(retrieval_func: Callable, query: Query) -> float
    def measure_index_size(index: Any) -> int
```

**Key Responsibilities**:
- Compute standard IR metrics (P@k, R@k, nDCG@k, MAP)
- Compare retrieval strategies
- Measure query latency and memory usage
- Generate evaluation reports

### 9. User Interface Module

**Purpose**: Provide local interaction with the system.

**Interface**:
```python
class UserInterface:
    def accept_query() -> str
    def select_strategy() -> str
    def display_results(results: List[SearchResult]) -> None
    def display_metrics(metrics: Dict) -> None
```

**Key Responsibilities**:
- Accept queries via CLI or Streamlit web interface
- Allow strategy selection
- Display ranked results with scores and snippets
- Show evaluation metrics

## Data Models

### Article
```python
@dataclass
class Article:
    id: int
    title: str
    content: str
    metadata: Dict[str, Any]
    raw_text: str
```

### ProcessedDocument
```python
@dataclass
class ProcessedDocument:
    id: int
    tokens: List[str]
    lemmas: List[str]
    entities: List[Entity]
    ngrams: List[str]
    original: Article
```

### Entity
```python
@dataclass
class Entity:
    text: str
    label: str  # PERSON, ORG, LOC, etc.
    start: int
    end: int
```

### ProcessedQuery
```python
@dataclass
class ProcessedQuery:
    original: str
    tokens: List[str]
    lemmas: List[str]
    entities: List[Entity]
    expanded_terms: List[str]
```

### SearchResult
```python
@dataclass
class SearchResult:
    doc_id: int
    score: float
    title: str
    snippet: str
    highlighted_entities: List[Entity]
```

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system—essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*


### Property Reflection

After analyzing all acceptance criteria, I've identified several areas where properties can be consolidated:

**Redundancies to address:**
- Properties 2.1-2.5 (preprocessing steps) can be partially consolidated into a comprehensive preprocessing consistency property
- Properties 6.2, 6.3, 6.4 (ranking order) share the same underlying property about descending score order
- Properties 7.2 and 7.3 can be combined into a single normalization and ranking property

**Unique properties to retain:**
- Round-trip properties (1.5, parsing/serialization)
- Boolean logic correctness (6.1)
- Index structure properties (4.1, 4.2, 4.3)
- Hybrid scoring combination (7.1)
- Preprocessing transformations (individual properties for lowercase, stopword removal, etc.)

### Correctness Properties

Property 1: File parsing completeness
*For any* valid CSV or JSON file containing articles with title, content, and metadata fields, parsing should extract all three fields for each article
**Validates: Requirements 1.1**

Property 2: Missing value handling
*For any* article with missing fields, the ingestion system should handle it gracefully without throwing exceptions and use default values
**Validates: Requirements 1.2**

Property 3: Deduplication correctness
*For any* list of articles containing duplicates based on content hash, the deduplication process should return only unique articles with no content hash appearing twice
**Validates: Requirements 1.3**

Property 4: Ingestion round-trip
*For any* set of articles, ingesting and then loading from storage should produce equivalent article data
**Validates: Requirements 1.5**

Property 5: Lowercase transformation
*For any* text, after preprocessing, all alphabetic characters should be lowercase
**Validates: Requirements 2.1**

Property 6: Punctuation removal
*For any* text containing punctuation, after preprocessing, no punctuation characters should remain in the tokens
**Validates: Requirements 2.2**

Property 7: Stopword filtering
*For any* text, after preprocessing with stopword removal, no tokens should match words in the stopword list
**Validates: Requirements 2.3**

Property 8: Tokenization consistency
*For any* text, tokenizing should produce a list of non-empty strings that when joined approximate the original text structure
**Validates: Requirements 2.4**

Property 9: Lemmatization reduction
*For any* text containing inflected word forms, after lemmatization, inflected forms should be reduced to base forms
**Validates: Requirements 2.5**

Property 10: Entity weight boosting
*For any* document, terms identified as named entities should have higher weights in the TF-IDF index than non-entity terms with similar frequency
**Validates: Requirements 3.2**

Property 11: N-gram extraction
*For any* text with N consecutive words, n-gram extraction should produce sequences of those consecutive words
**Validates: Requirements 3.3**

Property 12: Inverted index correctness
*For any* term appearing in a document, the Boolean inverted index should map that term to a list containing the document's ID
**Validates: Requirements 4.1**

Property 13: TF-IDF rare term weighting
*For any* two terms where one appears in fewer documents, the rarer term should have higher IDF weight
**Validates: Requirements 4.2**

Property 14: BM25 index completeness
*For any* document in the corpus, the BM25 index should store term frequencies and document length for that document
**Validates: Requirements 4.3**

Property 15: Embedding retrievability
*For any* document with generated embeddings, the embedding should be retrievable from the FAISS index using the document ID
**Validates: Requirements 4.4**

Property 16: N-gram indexing
*For any* n-gram extracted from documents, the n-gram should appear as a single indexable unit in the inverted index
**Validates: Requirements 4.5**

Property 17: Query-document preprocessing consistency
*For any* text, preprocessing it as a document and preprocessing it as a query should produce identical token sequences
**Validates: Requirements 5.1**

Property 18: Query expansion augmentation
*For any* query with expansion enabled, the expanded query should contain all original terms plus additional related terms
**Validates: Requirements 5.3**

Property 19: Query representation completeness
*For any* query, processing should generate all required representations: Boolean terms, TF-IDF vector, BM25 token list, and embedding vector
**Validates: Requirements 5.4**

Property 20: Boolean AND correctness
*For any* Boolean query with AND operator, all returned documents should contain all query terms
**Validates: Requirements 6.1**

Property 21: Boolean OR correctness
*For any* Boolean query with OR operator, all returned documents should contain at least one query term
**Validates: Requirements 6.1**

Property 22: Boolean NOT correctness
*For any* Boolean query with NOT operator, no returned documents should contain the negated term
**Validates: Requirements 6.1**

Property 23: Retrieval ranking order
*For any* retrieval strategy (TF-IDF, BM25, or embedding-based), results should be ranked in descending order by their relevance scores
**Validates: Requirements 6.2, 6.3, 6.4**

Property 24: Hybrid score computation
*For any* document with BM25, TF-IDF, and embedding scores, the hybrid score should equal α*BM25 + β*TF-IDF + γ*Embedding where α, β, γ are the configured weights
**Validates: Requirements 7.1**

Property 25: Score normalization bounds
*For any* set of scores from a retrieval strategy, after normalization, all scores should fall within the range [0, 1]
**Validates: Requirements 7.2**

Property 26: Hybrid ranking order
*For any* set of documents with hybrid scores, the final ranked list should be ordered by combined score in descending order
**Validates: Requirements 7.3**

Property 27: Reranking position changes
*For any* initial result list, after reranking the top-N results, at least some document positions should change based on semantic similarity
**Validates: Requirements 8.1**

Property 28: Snippet highlighting completeness
*For any* result snippet, all query terms and named entities appearing in the snippet should be marked with highlighting
**Validates: Requirements 8.2**

Property 29: Result field completeness
*For any* search result, the result object should contain doc_id, score, title, snippet, and highlighted entities
**Validates: Requirements 10.2**

Property 30: Strategy executability
*For any* selected retrieval strategy from {Boolean, TF-IDF, BM25, embedding, hybrid}, the system should execute that strategy and return results
**Validates: Requirements 10.3**

Property 31: Snippet query term inclusion
*For any* generated snippet, the snippet should contain at least one query term with surrounding context
**Validates: Requirements 10.5**

## Error Handling

### Data Ingestion Errors
- **File Not Found**: Log error and prompt user for correct path
- **Invalid Format**: Skip malformed records, log warnings, continue processing
- **Encoding Errors**: Attempt UTF-8, then Latin-1, then ignore errors with logging
- **Empty Files**: Return empty article list with warning

### Preprocessing Errors
- **NER Model Loading**: Fall back to rule-based entity extraction if model unavailable
- **Tokenization Failures**: Use simple whitespace splitting as fallback
- **Empty Documents**: Skip indexing, log warning

### Indexing Errors
- **Memory Overflow**: Implement batch processing for large corpora
- **FAISS Build Failure**: Fall back to brute-force similarity search
- **Embedding Model Unavailable**: Disable embedding-based retrieval, log warning

### Query Processing Errors
- **Empty Query**: Return error message to user
- **Invalid Boolean Syntax**: Attempt to parse as simple OR query
- **Expansion Dictionary Missing**: Skip expansion, use original query

### Retrieval Errors
- **Index Not Built**: Return error message indicating indexing required
- **No Results Found**: Return empty list with message
- **Score Computation Errors**: Log error, exclude problematic document

## Testing Strategy

The system will employ a dual testing approach combining unit tests and property-based tests to ensure comprehensive coverage.

### Unit Testing Approach

Unit tests will verify specific examples, edge cases, and integration points:

**Data Ingestion**:
- Test parsing of sample CSV and JSON files
- Test handling of files with missing fields
- Test duplicate detection with known duplicates

**Text Preprocessing**:
- Test preprocessing pipeline with sample texts
- Test edge cases: empty strings, special characters, very long texts
- Test NER with texts containing known entities

**Indexing**:
- Test index building with small document collections
- Test index persistence and loading
- Test FAISS integration with sample embeddings

**Retrieval**:
- Test each retrieval strategy with sample queries
- Test Boolean operators with known document sets
- Test score computation with hand-calculated examples

**Evaluation**:
- Test metric computation with known relevance judgments
- Test edge cases: empty result sets, perfect rankings

### Property-Based Testing Approach

Property-based tests will verify universal properties across all inputs using **Hypothesis** (Python's property-based testing library).

**Configuration**:
- Each property test will run a minimum of 100 iterations
- Tests will use custom generators for articles, queries, and documents
- Each test will be tagged with a comment referencing the design document property

**Test Tagging Format**:
```python
# Feature: enhanced-ir-system, Property 1: File parsing completeness
@given(articles=article_list_strategy())
def test_parsing_completeness(articles):
    ...
```

**Key Property Tests**:

1. **Preprocessing Properties** (Properties 5-9):
   - Generate random text strings
   - Verify lowercase, punctuation removal, stopword filtering
   - Verify tokenization and lemmatization behavior

2. **Index Structure Properties** (Properties 12-16):
   - Generate random document collections
   - Verify inverted index mappings
   - Verify TF-IDF and BM25 statistics

3. **Retrieval Logic Properties** (Properties 20-23):
   - Generate random queries and document sets
   - Verify Boolean logic correctness
   - Verify ranking order consistency

4. **Hybrid Ranking Properties** (Properties 24-26):
   - Generate random score combinations
   - Verify score computation and normalization
   - Verify ranking order

5. **Round-Trip Properties** (Property 4):
   - Generate random articles
   - Verify ingestion and loading preserve data

**Custom Generators**:
```python
@composite
def article_strategy(draw):
    return Article(
        id=draw(st.integers(min_value=0)),
        title=draw(st.text(min_size=1, max_size=100)),
        content=draw(st.text(min_size=10, max_size=1000)),
        metadata=draw(st.dictionaries(st.text(), st.text()))
    )

@composite
def query_strategy(draw):
    return draw(st.text(min_size=1, max_size=50))
```

### Integration Testing

- Test complete pipeline: ingestion → preprocessing → indexing → retrieval
- Test UI interactions with backend
- Test evaluation module with complete retrieval runs

### Performance Testing

- Benchmark query latency with varying corpus sizes
- Measure index build time and memory usage
- Profile bottlenecks for optimization

## Implementation Technologies

### Core Libraries

**Python 3.9+**: Primary implementation language

**Text Processing**:
- `spaCy`: NER and linguistic processing
- `nltk`: Stopwords, lemmatization, WordNet for query expansion
- `scikit-learn`: TF-IDF vectorization

**Indexing & Retrieval**:
- `rank-bm25`: BM25 implementation
- `sentence-transformers`: Local embedding generation
- `faiss-cpu`: Efficient similarity search

**Evaluation**:
- `numpy`: Numerical computations
- `pandas`: Data manipulation and metrics
- `matplotlib`/`seaborn`: Visualization

**Testing**:
- `pytest`: Unit testing framework
- `hypothesis`: Property-based testing library

**User Interface**:
- `streamlit`: Local web interface
- `click`: CLI framework

### Data Storage

- **Raw Data**: JSON files for reproducibility
- **Indices**: Pickle files for Python objects, FAISS index files for embeddings
- **Results**: JSON/CSV for evaluation metrics

## Deployment Considerations

### Local Execution Requirements

- Python 3.9+ environment
- 8GB+ RAM recommended for embedding generation
- 2GB+ disk space for models and indices
- No internet connection required after initial setup

### Model Downloads

Pre-trained models to download during setup:
- spaCy: `en_core_web_sm` or `en_core_web_md`
- sentence-transformers: `all-MiniLM-L6-v2` (lightweight) or `all-mpnet-base-v2` (higher quality)

### Configuration

System parameters configurable via config file:
```yaml
preprocessing:
  lowercase: true
  remove_stopwords: true
  lemmatize: true
  extract_entities: true
  ngram_range: [1, 3]

indexing:
  use_embeddings: true
  embedding_model: "all-MiniLM-L6-v2"
  bm25_k1: 1.5
  bm25_b: 0.75

retrieval:
  default_strategy: "hybrid"
  top_k: 10
  rerank_top_n: 20

hybrid_weights:
  alpha: 0.4  # BM25
  beta: 0.3   # TF-IDF
  gamma: 0.3  # Embeddings
```

## Future Enhancements

- Support for additional languages
- Query suggestion and autocomplete
- Relevance feedback for personalization
- Distributed indexing for very large corpora
- Advanced reranking with cross-encoders
- Support for multimedia content (images, videos)
