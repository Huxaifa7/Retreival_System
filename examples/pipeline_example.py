"""
Example script demonstrating the IR Pipeline usage.

This script shows how to use the IRPipeline class to:
1. Initialize the system
2. Ingest data
3. Build indices
4. Execute searches with different strategies
"""

import json
from pathlib import Path
from src.ir_pipeline import IRPipeline


def create_sample_data():
    """Create sample articles for demonstration."""
    articles = [
        {
            "title": "Introduction to Python Programming",
            "content": "Python is a high-level, interpreted programming language known for its simplicity and readability. It supports multiple programming paradigms including procedural, object-oriented, and functional programming."
        },
        {
            "title": "Machine Learning Fundamentals",
            "content": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on developing computer programs that can access data and use it to learn for themselves."
        },
        {
            "title": "Data Science and Analytics",
            "content": "Data science combines statistics, data analysis, machine learning, and domain knowledge to extract insights from structured and unstructured data. It involves collecting, processing, and analyzing large datasets."
        },
        {
            "title": "Web Development with Python",
            "content": "Python is widely used for web development with popular frameworks like Django and Flask. These frameworks provide tools and libraries for building robust web applications quickly and efficiently."
        },
        {
            "title": "Natural Language Processing",
            "content": "Natural language processing (NLP) is a branch of artificial intelligence that helps computers understand, interpret, and manipulate human language. NLP combines computational linguistics with machine learning and deep learning."
        },
        {
            "title": "Deep Learning and Neural Networks",
            "content": "Deep learning is a subset of machine learning based on artificial neural networks. It uses multiple layers to progressively extract higher-level features from raw input data."
        },
        {
            "title": "Python for Data Analysis",
            "content": "Python provides powerful libraries like pandas, NumPy, and matplotlib for data analysis and visualization. These tools make it easy to manipulate, analyze, and visualize complex datasets."
        },
        {
            "title": "Computer Vision Applications",
            "content": "Computer vision is a field of artificial intelligence that trains computers to interpret and understand the visual world. It uses deep learning models to accurately identify and classify objects."
        }
    ]
    
    # Save to file
    data_dir = Path('data/raw')
    data_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = data_dir / 'sample_articles.json'
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    
    print(f"Created sample data file: {output_file}")
    return str(output_file)


def main():
    """Main demonstration function."""
    print("=" * 80)
    print("IR Pipeline Demonstration")
    print("=" * 80)
    print()
    
    # Step 1: Create sample data
    print("Step 1: Creating sample data...")
    data_file = create_sample_data()
    print()
    
    # Step 2: Initialize pipeline
    print("Step 2: Initializing pipeline...")
    pipeline = IRPipeline()
    pipeline.initialize()
    print("✓ Pipeline initialized")
    print()
    
    # Step 3: Ingest data
    print("Step 3: Ingesting data...")
    num_articles = pipeline.ingest_data(data_file, format='json')
    print(f"✓ Loaded {num_articles} articles")
    print()
    
    # Step 4: Preprocess documents
    print("Step 4: Preprocessing documents...")
    num_processed = pipeline.preprocess_documents()
    print(f"✓ Preprocessed {num_processed} documents")
    print()
    
    # Step 5: Build indices
    print("Step 5: Building indices...")
    results = pipeline.build_indices()
    print(f"✓ Built indices: {results}")
    print()
    
    # Step 6: Get statistics
    print("Step 6: Pipeline statistics...")
    stats = pipeline.get_statistics()
    print(f"  - Initialized: {stats['initialized']}")
    print(f"  - Indexed: {stats['indexed']}")
    print(f"  - Articles: {stats['num_articles']}")
    print(f"  - Processed documents: {stats['num_processed_documents']}")
    print(f"  - Indices: {stats['indices']}")
    print()
    
    # Step 7: Execute searches with different strategies
    print("Step 7: Executing searches...")
    print()
    
    queries = [
        "machine learning algorithms",
        "python programming",
        "data analysis visualization"
    ]
    
    strategies = ['boolean', 'tfidf', 'bm25', 'hybrid']
    
    for query in queries:
        print(f"Query: '{query}'")
        print("-" * 80)
        
        for strategy in strategies:
            try:
                results = pipeline.search(
                    query=query,
                    strategy=strategy,
                    k=3,
                    enable_expansion=False,
                    enable_reranking=False
                )
                
                print(f"\n{strategy.upper()} Strategy ({len(results)} results):")
                
                for i, result in enumerate(results[:3], 1):
                    print(f"  {i}. [{result.score:.3f}] {result.title}")
                    # Print first 100 chars of snippet
                    snippet = result.snippet.replace('\n', ' ')[:100]
                    print(f"     {snippet}...")
                
            except Exception as e:
                print(f"\n{strategy.upper()} Strategy: Error - {e}")
        
        print()
        print("=" * 80)
        print()
    
    # Step 8: Demonstrate query expansion
    print("Step 8: Demonstrating query expansion...")
    query = "learning"
    
    print(f"\nQuery: '{query}'")
    print("-" * 80)
    
    # Without expansion
    results_no_exp = pipeline.search(
        query=query,
        strategy='bm25',
        k=5,
        enable_expansion=False
    )
    
    print(f"\nWithout expansion ({len(results_no_exp)} results):")
    for i, result in enumerate(results_no_exp[:3], 1):
        print(f"  {i}. [{result.score:.3f}] {result.title}")
    
    # With expansion
    results_with_exp = pipeline.search(
        query=query,
        strategy='bm25',
        k=5,
        enable_expansion=True
    )
    
    print(f"\nWith expansion ({len(results_with_exp)} results):")
    for i, result in enumerate(results_with_exp[:3], 1):
        print(f"  {i}. [{result.score:.3f}] {result.title}")
    
    print()
    print("=" * 80)
    print("Demonstration complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
