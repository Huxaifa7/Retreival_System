"""
Quick start script for Enhanced IR System.

This script automates the complete setup process:
1. Verifies Python version
2. Installs dependencies
3. Downloads models
4. Creates sample data
5. Runs basic tests
6. Demonstrates system functionality

Usage:
    python scripts/quick_start.py [--skip-tests] [--skip-demo]
"""

import sys
import subprocess
import argparse
from pathlib import Path


def check_python_version():
    """Check if Python version meets requirements."""
    print("Checking Python version...")
    version = sys.version_info
    
    if version.major < 3 or (version.major == 3 and version.minor < 9):
        print(f"✗ Python 3.9+ required, found {version.major}.{version.minor}")
        return False
    
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    return True


def install_dependencies():
    """Install required Python packages."""
    print("\nInstalling dependencies...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
            check=True,
            capture_output=True
        )
        print("✓ Dependencies installed")
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to install dependencies: {e}")
        return False


def download_models():
    """Download required models."""
    print("\nDownloading models...")
    try:
        subprocess.run(
            [sys.executable, "scripts/download_models.py"],
            check=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to download models: {e}")
        return False


def create_sample_data():
    """Create sample data for testing."""
    print("\nCreating sample data...")
    try:
        subprocess.run(
            [sys.executable, "scripts/create_sample_data.py"],
            check=True
        )
        return True
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed to create sample data: {e}")
        return False


def run_tests():
    """Run basic tests to verify installation."""
    print("\nRunning tests...")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-v", "--tb=short", "-x"],
            capture_output=True,
            text=True
        )
        
        if result.returncode == 0:
            print("✓ All tests passed")
            return True
        else:
            print("⚠ Some tests failed")
            print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
            return False
    except Exception as e:
        print(f"✗ Failed to run tests: {e}")
        return False


def run_demo():
    """Demonstrate system functionality."""
    print("\n" + "=" * 70)
    print("Running Demo")
    print("=" * 70)
    
    commands = [
        ("Ingesting sample data", 
         [sys.executable, "-m", "src.cli", "ingest", "data/raw/sample_articles.csv"]),
        ("Building indices", 
         [sys.executable, "-m", "src.cli", "index"]),
        ("Searching with hybrid strategy", 
         [sys.executable, "-m", "src.cli", "search", "artificial intelligence", 
          "--strategy", "hybrid", "--top-k", "3"]),
    ]
    
    for description, command in commands:
        print(f"\n{description}...")
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=60)
            if result.returncode == 0:
                print("✓ Success")
                # Show last few lines of output
                lines = result.stdout.strip().split('\n')
                if len(lines) > 10:
                    print("  ...")
                    for line in lines[-10:]:
                        print(f"  {line}")
                else:
                    for line in lines:
                        print(f"  {line}")
            else:
                print(f"✗ Failed: {result.stderr}")
                return False
        except subprocess.TimeoutExpired:
            print("✗ Command timed out")
            return False
        except Exception as e:
            print(f"✗ Error: {e}")
            return False
    
    return True


def print_next_steps():
    """Print next steps for the user."""
    print("\n" + "=" * 70)
    print("Setup Complete!")
    print("=" * 70)
    print("\nNext steps:")
    print("\n1. Try different search strategies:")
    print("   python -m src.cli search 'your query' --strategy boolean")
    print("   python -m src.cli search 'your query' --strategy tfidf")
    print("   python -m src.cli search 'your query' --strategy bm25")
    print("   python -m src.cli search 'your query' --strategy embedding")
    print("   python -m src.cli search 'your query' --strategy hybrid")
    
    print("\n2. Enable advanced features:")
    print("   python -m src.cli search 'query' --expand --rerank")
    
    print("\n3. Evaluate performance:")
    print("   python -m src.cli evaluate --queries-file data/raw/test_queries.json")
    
    print("\n4. Use the web interface:")
    print("   streamlit run src/web_interface.py")
    
    print("\n5. Use your own data:")
    print("   python -m src.cli ingest your_articles.csv")
    print("   python -m src.cli index")
    print("   python -m src.cli search 'your query'")
    
    print("\nDocumentation:")
    print("  - Installation: INSTALL.md")
    print("  - CLI Guide: docs/CLI_USAGE.md")
    print("  - Web UI Guide: docs/WEB_INTERFACE_USAGE.md")
    print("  - Configuration: docs/CONFIGURATION.md")


def main():
    """Main function to run quick start."""
    parser = argparse.ArgumentParser(
        description="Quick start setup for Enhanced IR System"
    )
    parser.add_argument(
        '--skip-tests',
        action='store_true',
        help='Skip running tests'
    )
    parser.add_argument(
        '--skip-demo',
        action='store_true',
        help='Skip running demo'
    )
    
    args = parser.parse_args()
    
    print("=" * 70)
    print("Enhanced IR System - Quick Start")
    print("=" * 70)
    print("\nThis script will:")
    print("  1. Check Python version")
    print("  2. Install dependencies")
    print("  3. Download models")
    print("  4. Create sample data")
    if not args.skip_tests:
        print("  5. Run tests")
    if not args.skip_demo:
        print("  6. Run demo")
    print("\nThis may take 5-10 minutes depending on your internet connection.")
    print()
    
    # Check Python version
    if not check_python_version():
        sys.exit(1)
    
    # Install dependencies
    if not install_dependencies():
        print("\n⚠ Failed to install dependencies. Please run manually:")
        print("  pip install -r requirements.txt")
        sys.exit(1)
    
    # Download models
    if not download_models():
        print("\n⚠ Failed to download models. Please run manually:")
        print("  python scripts/download_models.py")
        sys.exit(1)
    
    # Create sample data
    if not create_sample_data():
        print("\n⚠ Failed to create sample data. Please run manually:")
        print("  python scripts/create_sample_data.py")
        sys.exit(1)
    
    # Run tests
    if not args.skip_tests:
        if not run_tests():
            print("\n⚠ Some tests failed, but setup is complete.")
            print("  You can still use the system.")
    
    # Run demo
    if not args.skip_demo:
        if not run_demo():
            print("\n⚠ Demo failed, but setup is complete.")
            print("  You can still use the system manually.")
    
    # Print next steps
    print_next_steps()


if __name__ == "__main__":
    main()
