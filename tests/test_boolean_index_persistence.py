"""
Unit tests for Boolean index persistence (save/load functionality).
"""

import tempfile
import os
from pathlib import Path
from src.models import Article, ProcessedDocument
from src.boolean_index import BooleanIndex


def test_index_save_and_load():
    """Test that index can be saved and loaded correctly."""
    # Create some test documents
    doc1 = ProcessedDocument(
        id=1,
        tokens=['apple', 'banana'],
        lemmas=['apple', 'banana'],
        entities=[],
        ngrams=['apple banana'],
        original=Article(id=1, title="Doc 1", content="apple banana", metadata={})
    )
    
    doc2 = ProcessedDocument(
        id=2,
        tokens=['cat', 'dog'],
        lemmas=['cat', 'dog'],
        entities=[],
        ngrams=['cat dog'],
        original=Article(id=2, title="Doc 2", content="cat dog", metadata={})
    )
    
    # Build index
    index1 = BooleanIndex()
    index1.build([doc1, doc2])
    
    # Save to temporary file
    with tempfile.TemporaryDirectory() as tmpdir:
        index_path = os.path.join(tmpdir, 'test_index.pkl')
        index1.save(index_path)
        
        # Load into new index
        index2 = BooleanIndex()
        index2.load(index_path)
        
        # Verify the loaded index has the same data
        assert index2.index == index1.index
        assert index2.doc_ids == index1.doc_ids
        
        # Verify search works on loaded index
        results = index2.search(['apple'], operator='OR')
        assert 1 in results
        assert 2 not in results


def test_index_load_nonexistent_file():
    """Test that loading a nonexistent file raises FileNotFoundError."""
    index = BooleanIndex()
    
    try:
        index.load('/nonexistent/path/index.pkl')
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        pass  # Expected


if __name__ == '__main__':
    test_index_save_and_load()
    test_index_load_nonexistent_file()
    print("All persistence tests passed!")
