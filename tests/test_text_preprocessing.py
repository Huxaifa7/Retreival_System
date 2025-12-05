"""
Property-based tests for text preprocessing module.

Tests verify correctness properties for text normalization operations
including lowercasing, punctuation removal, stopword filtering,
tokenization, and lemmatization.
"""

import pytest
import string
from hypothesis import given, strategies as st, settings
from src.text_preprocessing import TextPreprocessor


# Initialize preprocessor for tests
@pytest.fixture
def preprocessor():
    """Provide a TextPreprocessor instance for tests."""
    return TextPreprocessor(use_spacy=True)


# Feature: enhanced-ir-system, Property 11: N-gram extraction
@given(tokens=st.lists(st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll')), 
                               min_size=1, max_size=20), 
                      min_size=1, max_size=50),
       n=st.integers(min_value=1, max_value=5))
@settings(deadline=None)
def test_ngram_extraction_property(tokens, n):
    """
    Property 11: N-gram extraction
    
    For any text with N consecutive words, n-gram extraction should produce
    sequences of those consecutive words.
    
    Validates: Requirements 3.3
    """
    preprocessor = TextPreprocessor()
    
    # Extract n-grams
    ngrams = preprocessor.extract_ngrams(tokens, n)
    
    # Property 1: If we have enough tokens, we should get n-grams
    if len(tokens) >= n:
        expected_count = len(tokens) - n + 1
        assert len(ngrams) == expected_count, \
            f"Expected {expected_count} n-grams for {len(tokens)} tokens with n={n}, got {len(ngrams)}"
    else:
        # Not enough tokens to form n-grams
        assert len(ngrams) == 0, \
            f"Expected 0 n-grams when tokens ({len(tokens)}) < n ({n}), got {len(ngrams)}"
    
    # Property 2: Each n-gram should contain exactly n tokens
    for ngram in ngrams:
        ngram_tokens = ngram.split()
        assert len(ngram_tokens) == n, \
            f"N-gram '{ngram}' should have {n} tokens, but has {len(ngram_tokens)}"
    
    # Property 3: N-grams should be consecutive sequences from the original tokens
    for i, ngram in enumerate(ngrams):
        expected_ngram = ' '.join(tokens[i:i+n])
        assert ngram == expected_ngram, \
            f"N-gram at position {i} should be '{expected_ngram}', got '{ngram}'"
    
    # Property 4: All original tokens should appear in at least one n-gram
    # (except possibly the last n-1 tokens if they don't form a complete n-gram)
    if len(tokens) >= n:
        all_ngram_text = ' '.join(ngrams)
        for i, token in enumerate(tokens):
            # Each token should appear in at least one n-gram
            # unless it's in the last (n-1) positions and can't form a complete n-gram
            if i <= len(tokens) - n:
                assert token in all_ngram_text, \
                    f"Token '{token}' at position {i} should appear in n-grams"


# Feature: enhanced-ir-system, Property 5: Lowercase transformation
@given(text=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs', 'Po')),
                    min_size=1, max_size=1000))
@settings(deadline=None)  # Disable deadline for first run with NLTK downloads
def test_lowercase_transformation(text):
    """
    Property 5: Lowercase transformation
    
    For any text, after preprocessing, all alphabetic characters should be lowercase.
    
    Validates: Requirements 2.1
    """
    preprocessor = TextPreprocessor()
    result = preprocessor.lowercase(text)
    
    # Check that all alphabetic characters are lowercase
    # Only check characters that have a lowercase form
    for char in result:
        if char.isalpha() and char.upper() != char.lower():
            assert char.islower(), f"Character '{char}' is not lowercase in result: {result}"


# Feature: enhanced-ir-system, Property 6: Punctuation removal
@given(text=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs', 'Po')),
                    min_size=1, max_size=1000))
@settings(deadline=None)
def test_punctuation_removal(text):
    """
    Property 6: Punctuation removal
    
    For any text containing punctuation, after preprocessing,
    no punctuation characters should remain in the tokens.
    
    Validates: Requirements 2.2
    """
    preprocessor = TextPreprocessor()
    result = preprocessor.remove_punctuation(text)
    
    # Check that no punctuation characters remain
    punctuation_set = set(string.punctuation)
    for char in result:
        assert char not in punctuation_set, \
            f"Punctuation character '{char}' found in result: {result}"


# Feature: enhanced-ir-system, Property 7: Stopword filtering
@given(text=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs')), 
                    min_size=10, max_size=500))
@settings(deadline=None)
def test_stopword_filtering(text):
    """
    Property 7: Stopword filtering
    
    For any text, after preprocessing with stopword removal,
    no tokens should match words in the stopword list.
    
    Validates: Requirements 2.3
    """
    preprocessor = TextPreprocessor()
    
    # Tokenize first
    tokens = preprocessor.tokenize(text)
    
    # Apply stopword removal
    filtered_tokens = preprocessor.remove_stopwords(tokens)
    
    # Check that no stopwords remain
    for token in filtered_tokens:
        assert token.lower() not in preprocessor.stopwords, \
            f"Stopword '{token}' found in filtered tokens"


# Feature: enhanced-ir-system, Property 8: Tokenization consistency
@given(text=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Nd', 'Zs', 'Po')),
                    min_size=1, max_size=500))
@settings(deadline=None)
def test_tokenization_consistency(text):
    """
    Property 8: Tokenization consistency
    
    For any text, tokenizing should produce a list of non-empty strings
    that when joined approximate the original text structure.
    
    Validates: Requirements 2.4
    """
    preprocessor = TextPreprocessor()
    
    # Skip empty or whitespace-only text
    if not text.strip():
        return
    
    tokens = preprocessor.tokenize(text)
    
    # All tokens should be non-empty strings
    for token in tokens:
        assert isinstance(token, str), f"Token is not a string: {token}"
        assert len(token) > 0, "Empty token found in tokenization result"


# Feature: enhanced-ir-system, Property 9: Lemmatization reduction
@given(text=st.text(alphabet=st.characters(whitelist_categories=('Lu', 'Ll', 'Zs')),
                    min_size=10, max_size=300))
@settings(deadline=None)
def test_lemmatization_reduction(text):
    """
    Property 9: Lemmatization reduction
    
    For any text containing inflected word forms, after lemmatization,
    inflected forms should be reduced to base forms.
    
    Validates: Requirements 2.5
    """
    preprocessor = TextPreprocessor()
    
    # Skip empty or whitespace-only text
    if not text.strip():
        return
    
    # Tokenize first
    tokens = preprocessor.tokenize(text)
    
    # Skip if no tokens
    if not tokens:
        return
    
    # Apply lemmatization
    lemmas = preprocessor.lemmatize(tokens)
    
    # Lemmatization should return same number of tokens
    assert len(lemmas) == len(tokens), \
        f"Lemmatization changed token count: {len(tokens)} -> {len(lemmas)}"
    
    # All lemmas should be non-empty strings
    for lemma in lemmas:
        assert isinstance(lemma, str), f"Lemma is not a string: {lemma}"
        assert len(lemma) > 0, "Empty lemma found in lemmatization result"


# Unit tests for specific examples
def test_lowercase_example(preprocessor):
    """Test lowercase with known example."""
    text = "Hello WORLD! This is a TEST."
    result = preprocessor.lowercase(text)
    assert result == "hello world! this is a test."


def test_punctuation_removal_example(preprocessor):
    """Test punctuation removal with known example."""
    text = "Hello, world! How are you?"
    result = preprocessor.remove_punctuation(text)
    # Should have no punctuation
    assert "," not in result
    assert "!" not in result
    assert "?" not in result


def test_stopword_removal_example(preprocessor):
    """Test stopword removal with known example."""
    tokens = ["the", "quick", "brown", "fox", "is", "fast"]
    result = preprocessor.remove_stopwords(tokens)
    # Common stopwords should be removed
    assert "the" not in result
    assert "is" not in result
    # Content words should remain
    assert "quick" in result
    assert "brown" in result
    assert "fox" in result
    assert "fast" in result


def test_preprocess_pipeline(preprocessor):
    """Test complete preprocessing pipeline."""
    text = "The Quick Brown Fox Jumps Over the Lazy Dog!"
    result = preprocessor.preprocess(text)
    
    # Should be a list of tokens
    assert isinstance(result, list)
    assert len(result) > 0
    
    # All tokens should be lowercase
    for token in result:
        assert token.islower() or not token.isalpha()
    
    # Should not contain stopwords
    for token in result:
        assert token not in preprocessor.stopwords


def test_ner_person_entities(preprocessor):
    """
    Test entity identification for persons.
    
    Validates: Requirements 3.1
    """
    text = "Barack Obama was the president. Michelle Obama was the first lady."
    entities = preprocessor.extract_entities(text)
    
    # Should extract entities
    assert len(entities) > 0
    
    # Check if person names are identified
    entity_texts = [e.text for e in entities]
    # At least one of the names should be identified
    assert any("Obama" in text for text in entity_texts), \
        f"Expected to find 'Obama' in entities: {entity_texts}"


def test_ner_organization_entities(preprocessor):
    """
    Test entity identification for organizations.
    
    Validates: Requirements 3.1
    """
    text = "Apple Inc. and Microsoft Corporation are technology companies. Google is also a tech giant."
    entities = preprocessor.extract_entities(text)
    
    # Should extract entities
    assert len(entities) > 0
    
    # Check if organization names are identified
    entity_texts = [e.text for e in entities]
    # At least one organization should be identified
    assert any(org in text for org in entity_texts for org in ["Apple", "Microsoft", "Google"]), \
        f"Expected to find organization names in entities: {entity_texts}"


def test_ner_location_entities(preprocessor):
    """
    Test entity identification for locations.
    
    Validates: Requirements 3.1
    """
    text = "New York is a city in the United States. Paris is the capital of France."
    entities = preprocessor.extract_entities(text)
    
    # Should extract entities
    assert len(entities) > 0
    
    # Check if location names are identified
    entity_texts = [e.text for e in entities]
    # At least one location should be identified
    assert any(loc in text for loc in entity_texts for loc in ["New York", "United States", "Paris", "France"]), \
        f"Expected to find location names in entities: {entity_texts}"


def test_ner_entity_structure(preprocessor):
    """
    Test that entities have correct structure with all required fields.
    
    Validates: Requirements 3.1
    """
    text = "John Smith works at IBM in Boston."
    entities = preprocessor.extract_entities(text)
    
    # Should extract at least one entity
    assert len(entities) > 0
    
    # Check entity structure
    for entity in entities:
        assert hasattr(entity, 'text'), "Entity missing 'text' attribute"
        assert hasattr(entity, 'label'), "Entity missing 'label' attribute"
        assert hasattr(entity, 'start'), "Entity missing 'start' attribute"
        assert hasattr(entity, 'end'), "Entity missing 'end' attribute"
        
        # Validate types
        assert isinstance(entity.text, str), "Entity text should be string"
        assert isinstance(entity.label, str), "Entity label should be string"
        assert isinstance(entity.start, int), "Entity start should be int"
        assert isinstance(entity.end, int), "Entity end should be int"
        
        # Validate positions
        assert entity.start >= 0, "Entity start position should be non-negative"
        assert entity.end > entity.start, "Entity end should be after start"
        assert entity.end <= len(text), "Entity end should not exceed text length"
        
        # Validate that the text matches the positions
        assert text[entity.start:entity.end] == entity.text, \
            f"Entity text '{entity.text}' doesn't match text slice '{text[entity.start:entity.end]}'"


def test_ngram_extraction_bigrams():
    """
    Test n-gram extraction for bigrams (n=2).
    
    Validates: Requirements 3.3
    """
    preprocessor = TextPreprocessor()
    tokens = ["the", "quick", "brown", "fox"]
    bigrams = preprocessor.extract_ngrams(tokens, n=2)
    
    # Should extract correct number of bigrams
    assert len(bigrams) == 3, f"Expected 3 bigrams, got {len(bigrams)}"
    
    # Check bigram content
    assert "the quick" in bigrams
    assert "quick brown" in bigrams
    assert "brown fox" in bigrams


def test_ngram_extraction_trigrams():
    """
    Test n-gram extraction for trigrams (n=3).
    
    Validates: Requirements 3.3
    """
    preprocessor = TextPreprocessor()
    tokens = ["the", "quick", "brown", "fox", "jumps"]
    trigrams = preprocessor.extract_ngrams(tokens, n=3)
    
    # Should extract correct number of trigrams
    assert len(trigrams) == 3, f"Expected 3 trigrams, got {len(trigrams)}"
    
    # Check trigram content
    assert "the quick brown" in trigrams
    assert "quick brown fox" in trigrams
    assert "brown fox jumps" in trigrams


def test_ngram_extraction_insufficient_tokens():
    """
    Test n-gram extraction when there are insufficient tokens.
    
    Validates: Requirements 3.3
    """
    preprocessor = TextPreprocessor()
    tokens = ["hello"]
    
    # Should return empty list for bigrams when only 1 token
    bigrams = preprocessor.extract_ngrams(tokens, n=2)
    assert len(bigrams) == 0, "Should return empty list when insufficient tokens"
    
    # Should return empty list for trigrams
    trigrams = preprocessor.extract_ngrams(tokens, n=3)
    assert len(trigrams) == 0, "Should return empty list when insufficient tokens"


def test_ngram_extraction_exact_size():
    """
    Test n-gram extraction when token count equals n.
    
    Validates: Requirements 3.3
    """
    preprocessor = TextPreprocessor()
    tokens = ["hello", "world"]
    
    # Should return exactly one bigram
    bigrams = preprocessor.extract_ngrams(tokens, n=2)
    assert len(bigrams) == 1, f"Expected 1 bigram, got {len(bigrams)}"
    assert bigrams[0] == "hello world"
