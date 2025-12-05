"""
Text preprocessing module for the Enhanced IR System.

This module provides text normalization and preprocessing functionality
including lowercasing, punctuation removal, tokenization, stopword removal,
lemmatization, named entity recognition, and n-gram extraction.
"""

import re
import string
from typing import List, Tuple
import nltk
from nltk.corpus import stopwords
from src.models import Entity

# Try to import spaCy, but make it optional
try:
    import spacy
    SPACY_AVAILABLE = True
except Exception:
    SPACY_AVAILABLE = False
    spacy = None


class TextPreprocessor:
    """
    Text preprocessing pipeline for consistent document and query processing.
    
    Applies normalization steps including lowercasing, punctuation removal,
    tokenization, stopword filtering, and lemmatization.
    """
    
    def __init__(self, use_spacy: bool = False):
        """
        Initialize the text preprocessor.
        
        Args:
            use_spacy: If True, use spaCy for tokenization and lemmatization.
                      If False, use NLTK for tokenization.
        """
        self.use_spacy = use_spacy and SPACY_AVAILABLE
        
        # Initialize spaCy if requested and available
        if self.use_spacy:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except (OSError, Exception) as e:
                # Fall back to NLTK if spaCy model not available or incompatible
                print(f"Warning: spaCy not available ({e}). Falling back to NLTK.")
                self.use_spacy = False
        
        # Download NLTK stopwords if not already present
        try:
            self.stopwords = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            self.stopwords = set(stopwords.words('english'))
        
        # Download NLTK punkt tokenizer if needed
        if not self.use_spacy:
            try:
                nltk.data.find('tokenizers/punkt_tab')
            except LookupError:
                nltk.download('punkt_tab', quiet=True)
            
            # Also download wordnet for lemmatization
            try:
                nltk.data.find('corpora/wordnet')
            except LookupError:
                nltk.download('wordnet', quiet=True)
                nltk.download('omw-1.4', quiet=True)
    
    def lowercase(self, text: str) -> str:
        """
        Convert text to lowercase.
        
        Args:
            text: Input text
            
        Returns:
            Lowercased text
        """
        return text.lower()
    
    def remove_punctuation(self, text: str) -> str:
        """
        Remove punctuation marks and special characters while preserving word boundaries.
        
        Args:
            text: Input text
            
        Returns:
            Text with punctuation removed
        """
        # Replace punctuation with spaces to preserve word boundaries
        # This regex matches any punctuation character
        text = re.sub(r'[' + re.escape(string.punctuation) + r']', ' ', text)
        # Collapse multiple spaces into single space
        text = re.sub(r'\s+', ' ', text)
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into individual words or subwords.
        
        Args:
            text: Input text
            
        Returns:
            List of tokens
        """
        if self.use_spacy:
            doc = self.nlp(text)
            return [token.text for token in doc]
        else:
            # Use NLTK word tokenizer
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
    
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Remove stopwords from token list.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of tokens with stopwords removed
        """
        return [token for token in tokens if token.lower() not in self.stopwords]
    
    def lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Apply lemmatization to reduce words to their base form.
        
        Args:
            tokens: List of tokens
            
        Returns:
            List of lemmatized tokens
        """
        if self.use_spacy:
            # Process tokens as a single text for spaCy
            text = " ".join(tokens)
            doc = self.nlp(text)
            return [token.lemma_ for token in doc]
        else:
            # Fall back to NLTK WordNet lemmatizer
            try:
                from nltk.stem import WordNetLemmatizer
                from nltk.corpus import wordnet
                
                # Ensure WordNet is downloaded
                try:
                    wordnet.ensure_loaded()
                except LookupError:
                    nltk.download('wordnet', quiet=True)
                    nltk.download('omw-1.4', quiet=True)
                
                lemmatizer = WordNetLemmatizer()
                return [lemmatizer.lemmatize(token) for token in tokens]
            except Exception:
                # If lemmatization fails, return original tokens
                return tokens
    
    def extract_entities(self, text: str) -> List[Entity]:
        """
        Extract named entities from text using spaCy NER.
        
        Identifies entities including persons (PERSON), organizations (ORG),
        locations (GPE, LOC), and other entity types.
        
        Args:
            text: Input text to extract entities from
            
        Returns:
            List of Entity objects with text, label, start, and end positions
        """
        entities = []
        
        if self.use_spacy:
            # Use spaCy for NER
            doc = self.nlp(text)
            for ent in doc.ents:
                entities.append(Entity(
                    text=ent.text,
                    label=ent.label_,
                    start=ent.start_char,
                    end=ent.end_char
                ))
        else:
            # Fall back to rule-based entity extraction if spaCy not available
            # This is a simple fallback - just identify capitalized sequences
            # In production, you'd want a more sophisticated approach
            import re
            # Match sequences of capitalized words (potential proper nouns)
            pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b'
            for match in re.finditer(pattern, text):
                entities.append(Entity(
                    text=match.group(),
                    label='UNKNOWN',  # Can't determine type without NER model
                    start=match.start(),
                    end=match.end()
                ))
        
        return entities
    
    def extract_ngrams(self, tokens: List[str], n: int = 2) -> List[str]:
        """
        Extract n-grams (sequences of n consecutive words) from tokens.
        
        Args:
            tokens: List of tokens to extract n-grams from
            n: Size of n-grams (2 for bigrams, 3 for trigrams, etc.)
            
        Returns:
            List of n-gram strings (tokens joined with spaces)
        """
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        
        if len(tokens) < n:
            # Not enough tokens to form n-grams of size n
            return []
        
        ngrams = []
        for i in range(len(tokens) - n + 1):
            ngram = ' '.join(tokens[i:i+n])
            ngrams.append(ngram)
        
        return ngrams
    
    def preprocess(self, text: str, 
                   apply_lowercase: bool = True,
                   apply_punctuation_removal: bool = True,
                   apply_stopword_removal: bool = True,
                   apply_lemmatization: bool = True) -> List[str]:
        """
        Apply complete preprocessing pipeline to text.
        
        This method chains all preprocessing steps in the correct order:
        1. Lowercase
        2. Remove punctuation
        3. Tokenize
        4. Remove stopwords
        5. Lemmatize
        
        Args:
            text: Input text to preprocess
            apply_lowercase: Whether to apply lowercasing
            apply_punctuation_removal: Whether to remove punctuation
            apply_stopword_removal: Whether to remove stopwords
            apply_lemmatization: Whether to apply lemmatization
            
        Returns:
            List of preprocessed tokens
        """
        # Step 1: Lowercase
        if apply_lowercase:
            text = self.lowercase(text)
        
        # Step 2: Remove punctuation
        if apply_punctuation_removal:
            text = self.remove_punctuation(text)
        
        # Step 3: Tokenize
        tokens = self.tokenize(text)
        
        # Step 4: Remove stopwords
        if apply_stopword_removal:
            tokens = self.remove_stopwords(tokens)
        
        # Step 5: Lemmatize
        if apply_lemmatization:
            tokens = self.lemmatize(tokens)
        
        # Filter out empty tokens
        tokens = [token for token in tokens if token.strip()]
        
        return tokens
