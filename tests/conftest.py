"""
Pytest configuration and fixtures for Enhanced IR System tests.
"""

import pytest
from hypothesis import settings, Verbosity

# Configure Hypothesis settings
settings.register_profile("default", max_examples=100, verbosity=Verbosity.normal)
settings.register_profile("ci", max_examples=200, verbosity=Verbosity.verbose)
settings.register_profile("dev", max_examples=10, verbosity=Verbosity.verbose)
settings.register_profile("debug", max_examples=10, verbosity=Verbosity.debug)

# Load the default profile
settings.load_profile("default")


@pytest.fixture
def sample_config():
    """Provide a sample configuration for tests."""
    return {
        "preprocessing": {
            "lowercase": True,
            "remove_stopwords": True,
            "lemmatize": True,
            "extract_entities": True,
            "ngram_range": [1, 3],
        },
        "indexing": {
            "use_embeddings": True,
            "embedding_model": "all-MiniLM-L6-v2",
            "bm25_k1": 1.5,
            "bm25_b": 0.75,
        },
        "retrieval": {
            "default_strategy": "hybrid",
            "top_k": 10,
            "rerank_top_n": 20,
        },
        "hybrid_weights": {
            "alpha": 0.4,
            "beta": 0.3,
            "gamma": 0.3,
        },
    }
