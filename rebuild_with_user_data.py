"""
Rebuild indices with user's Articles.csv data
This script will properly load and index your CSV file
"""

import sys
from pathlib import Path
import json

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / 'src'))

print("="*60)
print("Rebuilding Indices with Your Articles.csv")
print("="*60)

# Step 1: Load the CSV
print("\n[1/6] Loading your CSV file...")
from data_ingestion import DataIngestion

csv_path = r"D:\MSDS\IR_Assignment\data\raw\Articles.csv"
ingestion = DataIngestion()

try:
    articles = ingestion.load_articles(csv_path, format='csv')
    print(f"✓ Loaded {len(articles)} articles from CSV")
    
    # Show first article info
    if articles:
        print(f"\nFirst article preview:")
        print(f"  Title: {articles[0].title[:50]}...")
        print(f"  Content length: {len(articles[0].content)} characters")
except Exception as e:
    print(f"✗ Error loading CSV: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Step 2: Save ingested articles
print("\n[2/6] Saving ingested articles...")
ingested_path = Path("data/processed/ingested_articles.json")
ingested_path.parent.mkdir(parents=True, exist_ok=True)

with open(ingested_path, 'w', encoding='utf-8') as f:
    json.dump([{
        'id': art.id,
        'title': art.title,
        'content': art.content,
        'metadata': art.metadata,
        'raw_text': art.raw_text
    } for art in articles], f, indent=2)

print(f"✓ Saved {len(articles)} articles to {ingested_path}")

# Step 3: Preprocess articles
print("\n[3/6] Preprocessing articles (this takes time for spaCy models)...")
from text_preprocessing import TextPreprocessor
from models import ProcessedDocument

preprocessor = TextPreprocessor()
processed_docs = []

for i, article in enumerate(articles, 1):
    print(f"  Processing {i}/{len(articles)}: {article.title[:40]}...", end='\r')
    
    try:
        # Preprocess content
        tokens = preprocessor.preprocess(article.content)
        lemmas = tokens  # Already lemmatized
        
        # Extract entities
        entities = preprocessor.extract_entities(article.content)
        
        # Extract n-grams
        ngrams = []
        for n in [2, 3]:
            ngrams.extend(preprocessor.extract_ngrams(tokens, n))
        
        # Create ProcessedDocument
        processed_doc = ProcessedDocument(
            id=article.id,
            tokens=tokens,
            lemmas=lemmas,
            entities=entities,
            ngrams=ngrams,
            original=article
        )
        
        processed_docs.append(processed_doc)
    except Exception as e:
        print(f"\n  Warning: Error processing article {i}: {e}")
        continue

print(f"\n✓ Preprocessed {len(processed_docs)} articles")

# Step 4: Save processed documents for web interface
print("\n[4/6] Saving processed documents...")

# Save to indices directory (for web interface)
indices_docs_path = Path("data/indices/processed_documents.json")
indices_docs_path.parent.mkdir(parents=True, exist_ok=True)

with open(indices_docs_path, 'w', encoding='utf-8') as f:
    json.dump([{
        'id': doc.id,
        'title': doc.original.title,
        'content': doc.original.content,
        'metadata': doc.original.metadata,
        'raw_text': doc.original.raw_text,
        'tokens': doc.tokens,
        'lemmas': doc.lemmas,
        'ngrams': doc.ngrams
    } for doc in processed_docs], f, indent=2)

print(f"✓ Saved to {indices_docs_path}")

# Step 5: Build indices
print("\n[5/6] Building search indices...")

# Boolean Index
from boolean_index import BooleanIndex
boolean_idx = BooleanIndex()
boolean_idx.build(processed_docs)
boolean_idx.save("data/indices/boolean_index.pkl")
print("  ✓ Boolean index")

# TF-IDF Index
from tfidf_index import TFIDFIndex
tfidf_idx = TFIDFIndex()
tfidf_idx.build(processed_docs)
tfidf_idx.save("data/indices/tfidf_index.pkl")
print("  ✓ TF-IDF index")

# BM25 Index
from bm25_index import BM25Index
bm25_idx = BM25Index()
bm25_idx.build(processed_docs)
bm25_idx.save("data/indices/bm25_index.pkl")
print("  ✓ BM25 index")

# Step 6: Summary
print("\n[6/6] Complete!")
print("="*60)
print(f"✓ Successfully indexed {len(processed_docs)} articles")
print("="*60)
print("\nYour IR system is ready!")
print("\nNext steps:")
print("  1. Go to your web browser (http://localhost:8501)")
print("  2. Click 'Load System' button in the sidebar")
print("  3. Start searching!")
print("\nExample searches based on your data:")
if processed_docs:
    # Show some sample terms from first article
    sample_terms = processed_docs[0].tokens[:5]
    print(f"  - Try searching: {' '.join(sample_terms[:3])}")
print("="*60)
