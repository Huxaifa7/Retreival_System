"""
Script to download required models for the Enhanced IR System.

This script downloads:
- spaCy English language model (en_core_web_sm)
- NLTK data packages (stopwords, wordnet, punkt, omw-1.4)
- sentence-transformers model (all-MiniLM-L6-v2)

Usage:
    python scripts/download_models.py [--model-size {sm|md|lg}]
"""

import sys
import subprocess
import argparse
from pathlib import Path


def download_spacy_model(model_size="sm"):
    """Download spaCy English model.
    
    Args:
        model_size: Size of model to download (sm, md, or lg)
    """
    model_name = f"en_core_web_{model_size}"
    print(f"Downloading spaCy model: {model_name}...")
    try:
        subprocess.run(
            [sys.executable, "-m", "spacy", "download", model_name],
            check=True
        )
        print(f"✓ spaCy model {model_name} downloaded successfully")
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to download spaCy model: {e}")
        return False
    return True


def download_nltk_data():
    """Download required NLTK data."""
    print("Downloading NLTK data...")
    try:
        import nltk
        
        datasets = ['stopwords', 'wordnet', 'punkt', 'omw-1.4', 'averaged_perceptron_tagger']
        for dataset in datasets:
            print(f"  Downloading {dataset}...")
            nltk.download(dataset, quiet=True)
        
        print("✓ NLTK data downloaded successfully")
    except Exception as e:
        print(f"✗ Failed to download NLTK data: {e}")
        return False
    return True


def download_sentence_transformer_model(model_name="all-MiniLM-L6-v2"):
    """Download sentence-transformers model.
    
    Args:
        model_name: Name of the sentence-transformers model
    """
    print(f"Downloading sentence-transformers model: {model_name}...")
    try:
        from sentence_transformers import SentenceTransformer
        
        # This will download the model if not already cached
        model = SentenceTransformer(model_name)
        print(f"✓ sentence-transformers model {model_name} downloaded successfully")
        
        # Verify model works
        test_embedding = model.encode("test sentence")
        print(f"  Model verified (embedding dimension: {len(test_embedding)})")
        
    except Exception as e:
        print(f"✗ Failed to download sentence-transformers model: {e}")
        return False
    return True


def verify_installation():
    """Verify that all required packages are installed."""
    print("\nVerifying installation...")
    
    required_packages = [
        'spacy',
        'nltk',
        'sentence_transformers',
        'sklearn',
        'rank_bm25',
        'faiss',
        'streamlit',
        'click',
        'yaml',
        'pandas',
        'numpy',
        'hypothesis',
        'pytest'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            __import__(package)
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (missing)")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠ Missing packages: {', '.join(missing_packages)}")
        print("Please run: pip install -r requirements.txt")
        return False
    
    print("\n✓ All required packages are installed")
    return True


def create_directories():
    """Create necessary directories if they don't exist."""
    print("\nCreating directory structure...")
    
    directories = [
        'data/raw',
        'data/processed',
        'data/indices',
        'data/results',
        'models',
        'config'
    ]
    
    for directory in directories:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        print(f"  ✓ {directory}")
    
    print("✓ Directory structure created")
    return True


def main():
    """Main function to download all required models."""
    parser = argparse.ArgumentParser(
        description="Download required models for Enhanced IR System"
    )
    parser.add_argument(
        '--model-size',
        choices=['sm', 'md', 'lg'],
        default='sm',
        help='Size of spaCy model to download (default: sm)'
    )
    parser.add_argument(
        '--embedding-model',
        default='all-MiniLM-L6-v2',
        help='Sentence-transformers model to download (default: all-MiniLM-L6-v2)'
    )
    parser.add_argument(
        '--skip-verify',
        action='store_true',
        help='Skip installation verification'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Enhanced IR System - Setup Script")
    print("=" * 70)
    print()
    
    success = True
    
    # Verify installation
    if not args.skip_verify:
        if not verify_installation():
            print("\n⚠ Please install missing packages before continuing.")
            sys.exit(1)
        print()
    
    # Create directories
    if not create_directories():
        success = False
    print()
    
    # Download spaCy model
    if not download_spacy_model(args.model_size):
        success = False
    print()
    
    # Download NLTK data
    if not download_nltk_data():
        success = False
    print()
    
    # Download sentence-transformers model
    if not download_sentence_transformer_model(args.embedding_model):
        success = False
    print()
    
    if success:
        print("=" * 70)
        print("✓ Setup completed successfully!")
        print("=" * 70)
        print("\nNext steps:")
        print("  1. Create sample data: python scripts/create_sample_data.py")
        print("  2. Run tests: pytest")
        print("  3. Try the CLI: python -m src.cli --help")
        print("  4. Start web interface: streamlit run src/web_interface.py")
    else:
        print("=" * 70)
        print("✗ Setup failed. Please check the errors above.")
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
