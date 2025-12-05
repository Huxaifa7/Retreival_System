# Implementation Plan

- [x] 1. Set up project structure and dependencies







  - Create directory structure: `src/`, `tests/`, `data/`, `models/`, `config/`
  - Create `requirements.txt` with core dependencies: spacy, nltk, scikit-learn, rank-bm25, sentence-transformers, faiss-cpu, hypothesis, pytest, streamlit, click
  - Create configuration file structure with YAML support
  - Set up testing framework with pytest configuration
  - _Requirements: All_

- [x] 2. Implement data models and core data structures





  - [x] 2.1 Create data model classes


    - Implement `Article` dataclass with id, title, content, metadata, raw_text
    - Implement `ProcessedDocument` dataclass with tokens, lemmas, entities, ngrams
    - Implement `Entity` dataclass with text, label, start, end positions
    - Implement `ProcessedQuery` dataclass with original, tokens, lemmas, entities, expanded_terms
    - Implement `SearchResult` dataclass with doc_id, score, title, snippet, highlighted_entities
    - _Requirements: 1.1, 2.1, 5.1, 10.2_

  - [x] 2.2 Write property test for data models



    - **Property 1: File parsing completeness**
    - **Validates: Requirements 1.1**

- [x] 3. Implement data ingestion module





  - [x] 3.1 Create DataIngestion class with file loading


    - Implement `load_articles()` to parse CSV and JSON files
    - Implement article validation with field checking
    - Implement missing value handling with default values
    - Implement duplicate detection using content hashing
    - Implement encoding error handling with fallback strategies
    - Implement raw data storage to JSON format
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

  - [x] 3.2 Write property test for missing value handling



    - **Property 2: Missing value handling**
    - **Validates: Requirements 1.2**

  - [x] 3.3 Write property test for deduplication



    - **Property 3: Deduplication correctness**
    - **Validates: Requirements 1.3**

  - [x] 3.4 Write property test for ingestion round-trip





    - **Property 4: Ingestion round-trip**
    - **Validates: Requirements 1.5**


- [x] 4. Implement text preprocessing module




  - [x] 4.1 Create TextPreprocessor class with normalization pipeline


    - Implement `lowercase()` transformation
    - Implement `remove_punctuation()` with regex
    - Implement `tokenize()` using spaCy or NLTK
    - Implement `remove_stopwords()` with NLTK stopword list
    - Implement `lemmatize()` using spaCy lemmatizer
    - Implement `preprocess()` method that chains all steps
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5_

  - [x] 4.2 Write property test for lowercase transformation








    - **Property 5: Lowercase transformation**
    - **Validates: Requirements 2.1**

  - [x] 4.3 Write property test for punctuation removal



    - **Property 6: Punctuation removal**
    - **Validates: Requirements 2.2**

  - [x] 4.4 Write property test for stopword filtering



    - **Property 7: Stopword filtering**
    - **Validates: Requirements 2.3**

  - [x] 4.5 Write property test for tokenization consistency



    - **Property 8: Tokenization consistency**
    - **Validates: Requirements 2.4**

  - [x] 4.6 Write property test for lemmatization



    - **Property 9: Lemmatization reduction**
    - **Validates: Requirements 2.5**

- [x] 5. Implement NER and n-gram extraction





  - [x] 5.1 Add NER and n-gram functionality to TextPreprocessor


    - Implement `extract_entities()` using spaCy NER
    - Implement `extract_ngrams()` for bigrams and trigrams
    - Integrate entity extraction into preprocessing pipeline
    - _Requirements: 3.1, 3.3_

  - [x] 5.2 Write unit test for NER with known entities



    - Test entity identification for persons, organizations, locations
    - _Requirements: 3.1_

  - [x] 5.3 Write property test for n-gram extraction



    - **Property 11: N-gram extraction**
    - **Validates: Requirements 3.3**

- [x] 6. Implement Boolean index





  - [x] 6.1 Create BooleanIndex class

    - Implement `build()` to create inverted index from processed documents
    - Implement `search()` with AND, OR, NOT operators
    - Implement index persistence (save/load)
    - _Requirements: 4.1, 6.1_

  - [x] 6.2 Write property test for inverted index correctness



    - **Property 12: Inverted index correctness**
    - **Validates: Requirements 4.1**

  - [x] 6.3 Write property tests for Boolean operators



    - **Property 20: Boolean AND correctness**
    - **Property 21: Boolean OR correctness**
    - **Property 22: Boolean NOT correctness**
    - **Validates: Requirements 6.1**

- [x] 7. Implement TF-IDF index





  - [x] 7.1 Create TFIDFIndex class


    - Implement `build()` using scikit-learn TfidfVectorizer
    - Implement entity weight boosting in TF-IDF computation
    - Implement `get_vector()` to retrieve document vectors
    - Implement `compute_similarity()` for cosine similarity
    - Implement index persistence
    - _Requirements: 4.2, 3.2, 6.2_


  - [x] 7.2 Write property test for TF-IDF rare term weighting


    - **Property 13: TF-IDF rare term weighting**
    - **Validates: Requirements 4.2**

  - [x] 7.3 Write property test for entity weight boosting



    - **Property 10: Entity weight boosting**
    - **Validates: Requirements 3.2**

- [x] 8. Implement BM25 index





  - [x] 8.1 Create BM25Index class


    - Implement `build()` using rank-bm25 library
    - Store term frequencies and document lengths
    - Implement `score()` method for BM25 scoring
    - Implement index persistence
    - _Requirements: 4.3, 6.3_


  - [x] 8.2 Write property test for BM25 index completeness


    - **Property 14: BM25 index completeness**
    - **Validates: Requirements 4.3**
-

- [x] 9. Implement embedding index







  - [x] 9.1 Create EmbeddingIndex class

    - Implement `build()` using sentence-transformers
    - Generate embeddings for all documents
    - Implement FAISS index creation and storage
    - Implement `add_embeddings()` for incremental indexing
    - Implement `search()` for k-nearest neighbor retrieval
    - Implement index persistence
    - _Requirements: 4.4, 6.4_


  - [x] 9.2 Write property test for embedding retrievability




    - **Property 15: Embedding retrievability**
    - **Validates: Requirements 4.4**

- [x] 10. Implement n-gram indexing integration





  - [x] 10.1 Integrate n-grams into all index types

    - Modify Boolean index to treat n-grams as single terms
    - Modify TF-IDF index to include n-grams
    - Modify BM25 index to include n-grams
    - _Requirements: 4.5_

  - [x] 10.2 Write property test for n-gram indexing



    - **Property 16: N-gram indexing**
    - **Validates: Requirements 4.5**

- [x] 11. Checkpoint - Ensure all indexing tests pass





  - Ensure all tests pass, ask the user if questions arise.


- [x] 12. Implement query processing module


  - [x] 12.1 Create QueryProcessor class


    - Implement `process_query()` using same preprocessing as documents
    - Implement `expand_query()` using WordNet synonyms
    - Implement `to_boolean()` for Boolean query representation
    - Implement `to_tfidf_vector()` for TF-IDF representation
    - Implement `to_bm25_terms()` for BM25 representation
    - Implement `to_embedding()` for embedding representation
    - _Requirements: 5.1, 5.2, 5.3, 5.4_

  - [x] 12.2 Write property test for query-document preprocessing consistency



    - **Property 17: Query-document preprocessing consistency**
    - **Validates: Requirements 5.1**

  - [x] 12.3 Write property test for query expansion



    - **Property 18: Query expansion augmentation**
    - **Validates: Requirements 5.3**

  - [x] 12.4 Write property test for query representation completeness















    - **Property 19: Query representation completeness**
    - **Validates: Requirements 5.4**



- [x] 13. Implement retrieval engine





  - [x] 13.1 Create RetrievalEngine class


    - Implement `boolean_search()` using BooleanIndex
    - Implement `tfidf_search()` with cosine similarity ranking
    - Implement `bm25_search()` with BM25 scoring
    - Implement `embedding_search()` with FAISS similarity
    - Ensure all methods return ranked results
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

  - [ ]* 13.2 Write property test for retrieval ranking order
    - **Validates: Requirements 6.2, 6.3, 6.4**

    - **Validates: Requirements 6.2, 6.3, 6.4**

- [x] 14. Implement hybrid ranking module












  - [x] 14.1 Create HybridRanker class


    - Implement `normalize_scores()` to scale scores to [0, 1]
    - Implement `combine_scores()` with weighted combination
    - Implement `rank()` to sort by combined scores
    - Make weight parameters (alpha, beta, gamma) configurable
    - _Requirements: 7.1, 7.2, 7.3_

  - [ ]* 14.2 Write property test for hybrid score computation
    - **Property 24: Hybrid score computation**
    - **Validates: Requirements 7.1**

  - [ ]* 14.3 Write property test for score normalization
    - **Property 25: Score normalization bounds**
    - **Validates: Requirements 7.2**

  - [ ]* 14.4 Write property test for hybrid ranking order
    - **Property 26: Hybrid ranking order**
    - **Validates: Requirements 7.3**
-


- [x] 15. Implement reranking module








  - [x] 15.1 Create Reranker class


    - Implement `rerank()` using embedding similarity for top-N results
    - Implement `highlight_terms()` to mark query terms and entities
    - Implement `generate_snippet()` to extract relevant text excerpts
    - _Requirements: 8.1, 8.2, 8.3, 10.5_

  - [ ]* 15.2 Write property test for reranking position changes
    - **Property 27: Reranking position changes**
    - **Validates: Requirements 8.1**

  - [ ]* 15.3 Write property test for snippet highlighting
    - **Property 28: Snippet highlighting completeness**
    - **Validates: Requirements 8.2**

  - [ ]* 15.4 Write property test for snippet query term inclusion
    - **Property 31: Snippet query term inclusion**




    - **Validates: Requirements 10.5**



- [x] 16. Checkpoint - Ensure all retrieval and ranking tests pass










  - Ensure all tests pass, ask the user if questions arise.

  - Ensure all tests pass, ask the user if questions arise.

- [x] 17. Implement evaluation module





  - [x] 17.1 Create Evaluator class


    - Implement `precision_at_k()` metric
    - Implement `recall_at_k()` metric
    - Implement `ndcg_at_k()` metric
    - Implement `mean_average_precision()` metric
    - Implement `measure_query_time()` for latency measurement
    - Implement `measure_index_size()` for memory footprint
    - Implement report generation with tables and charts
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

  - [x] 17.2 Write unit tests for metric computation
    - Test metrics with known relevance judgments
    - Test edge cases: empty results, perfect rankings
    - _Requirements: 9.1_

  - [x] 17.3 Write property tests for timing and memory measurements
    - **Property for timing**: Query execution time should be positive
    - **Property for memory**: Index size should be positive
    - **Validates: Requirements 9.3, 9.4**

- [x] 18. Implement configuration management




  - [x] 18.1 Create configuration system


    - Implement YAML configuration file loading
    - Define default configuration values
    - Implement configuration validation
    - Make all system parameters configurable (preprocessing options, index parameters, hybrid weights)
    - _Requirements: All_

- [x] 19. Implement command-line interface




  - [x] 19.1 Create CLI using Click


    - Implement `ingest` command for data loading
    - Implement `index` command for building indices
    - Implement `search` command for query execution
    - Implement `evaluate` command for running evaluations
    - Add strategy selection options (Boolean, TF-IDF, BM25, embedding, hybrid)
    - _Requirements: 10.1, 10.3_

  - [ ]* 19.2 Write property test for strategy executability
    - **Property 30: Strategy executability**
    - **Validates: Requirements 10.3**

- [x] 20. Implement web interface






  - [x] 20.1 Create Streamlit web interface



    - Implement query input form
    - Implement strategy selection dropdown
    - Implement results display with scores, snippets, and highlighted entities
    - Implement configuration panel for hybrid weights
    - Add evaluation metrics display
    - _Requirements: 10.1, 10.2, 10.3_

  - [ ]* 20.2 Write property test for result field completeness
    - **Property 29: Result field completeness**
    - **Validates: Requirements 10.2**

- [-] 21. Implement end-to-end integration



  - [x] 21.1 Wire all components together


    - Create main pipeline class that orchestrates all modules
    - Implement error handling throughout the pipeline
    - Add logging for debugging and monitoring
    - Ensure all components work together seamlessly
    - _Requirements: All_

  - [ ]* 21.2 Write integration tests
    - Test complete pipeline: ingestion → preprocessing → indexing → retrieval
    - Test UI interactions with backend
    - Test evaluation with complete retrieval runs
    - _Requirements: All_

- [x] 22. Create setup and documentation




  - [x] 22.1 Create setup scripts


    - Implement model download script for spaCy and sentence-transformers
    - Create installation instructions
    - Create sample data for testing
    - _Requirements: All_

  - [ ]* 22.2 Create user documentation
    - Write README with usage instructions
    - Document configuration options
    - Provide example queries and expected results
    - _Requirements: 10.1_

- [x] 23. Final checkpoint - Complete system validation
  - Ensure all tests pass, ask the user if questions arise.
  - Run complete evaluation on sample dataset
  - Verify all retrieval strategies work correctly
  - Confirm system operates entirely locally
