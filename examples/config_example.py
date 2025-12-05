"""
Example demonstrating the configuration system.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_loader import ConfigLoader

def main():
    print("=" * 60)
    print("Configuration System Example")
    print("=" * 60)
    
    # 1. Load default configuration
    print("\n1. Loading default configuration...")
    config = ConfigLoader()
    print(f"   Default strategy: {config.get('retrieval.default_strategy')}")
    print(f"   BM25 k1: {config.get('indexing.bm25_k1')}")
    print(f"   Top-k results: {config.get('retrieval.top_k')}")
    
    # 2. Get configuration sections
    print("\n2. Getting configuration sections...")
    preprocessing = config.get_section('preprocessing')
    print(f"   Preprocessing options: {list(preprocessing.keys())}")
    
    hybrid_weights = config.get_section('hybrid_weights')
    print(f"   Hybrid weights: alpha={hybrid_weights['alpha']}, "
          f"beta={hybrid_weights['beta']}, gamma={hybrid_weights['gamma']}")
    
    # 3. Update configuration
    print("\n3. Updating configuration...")
    config.update('retrieval.top_k', 20)
    print(f"   Updated top-k to: {config.get('retrieval.top_k')}")
    
    # 4. Create custom configuration
    print("\n4. Creating custom configuration...")
    custom_config = {
        'preprocessing': {
            'lowercase': True,
            'remove_stopwords': False,  # Keep stopwords
            'lemmatize': True,
            'extract_entities': True,
            'ngram_range': [1, 2],
            'stopwords_language': 'english'
        },
        'indexing': {
            'use_embeddings': True,
            'embedding_model': 'all-MiniLM-L6-v2',
            'bm25_k1': 2.0,  # Custom BM25 parameter
            'bm25_b': 0.75,
            'entity_boost_factor': 2.0  # Higher entity boost
        },
        'retrieval': {
            'default_strategy': 'bm25',
            'top_k': 15,
            'rerank_top_n': 30
        },
        'hybrid_weights': {
            'alpha': 0.5,
            'beta': 0.3,
            'gamma': 0.2
        }
    }
    
    custom = ConfigLoader.from_dict(custom_config, validate=True)
    print(f"   Custom BM25 k1: {custom.get('indexing.bm25_k1')}")
    print(f"   Custom entity boost: {custom.get('indexing.entity_boost_factor')}")
    print("   ✓ Configuration validated successfully!")
    
    # 5. Demonstrate validation
    print("\n5. Demonstrating validation...")
    try:
        invalid_config = {
            'preprocessing': {},
            'indexing': {'bm25_k1': -1.0},  # Invalid: must be positive
            'retrieval': {'default_strategy': 'bm25', 'top_k': 10, 'rerank_top_n': 10},
            'hybrid_weights': {'alpha': 0.4, 'beta': 0.3, 'gamma': 0.3}
        }
        ConfigLoader.from_dict(invalid_config, validate=True)
    except ValueError as e:
        print(f"   ✗ Validation failed (as expected):")
        print(f"     {str(e).split(':')[0]}")
    
    # 6. Merge with defaults
    print("\n6. Merging partial config with defaults...")
    partial_config = {
        'preprocessing': {'lowercase': False},
        'indexing': {},
        'retrieval': {'top_k': 25, 'default_strategy': 'hybrid', 'rerank_top_n': 30},
        'hybrid_weights': {'alpha': 0.4, 'beta': 0.3, 'gamma': 0.3}
    }
    
    merged = ConfigLoader.from_dict(partial_config, validate=False)
    merged.merge_with_defaults()
    print(f"   Lowercase (custom): {merged.get('preprocessing.lowercase')}")
    print(f"   Lemmatize (default): {merged.get('preprocessing.lemmatize')}")
    print(f"   BM25 k1 (default): {merged.get('indexing.bm25_k1')}")
    
    print("\n" + "=" * 60)
    print("Configuration system working correctly!")
    print("=" * 60)

if __name__ == "__main__":
    main()
