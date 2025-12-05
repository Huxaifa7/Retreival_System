# Installation Guide

This guide provides step-by-step instructions for setting up the Enhanced Information Retrieval System.

## Table of Contents

1. [System Requirements](#system-requirements)
2. [Quick Start](#quick-start)
3. [Detailed Installation](#detailed-installation)
4. [Verification](#verification)
5. [Troubleshooting](#troubleshooting)

## System Requirements

### Hardware Requirements

- **RAM**: 8GB minimum (16GB recommended for large datasets)
- **Disk Space**: 2GB minimum for models and indices
- **CPU**: Multi-core processor recommended for faster indexing

### Software Requirements

- **Python**: 3.9 or higher
- **Operating System**: Windows, macOS, or Linux
- **Internet Connection**: Required for initial model downloads only

## Quick Start

For experienced users, here's the fastest way to get started:

```bash
# Clone or download the repository
git clone <repository-url>
cd enhanced-ir-system

# Install dependencies
pip install -r requirements.txt

# Download models and create sample data
python scripts/download_models.py
python scripts/create_sample_data.py

# Run tests to verify installation
pytest

# Try the system
python -m src.cli ingest data/raw/sample_articles.csv
python -m src.cli index
python -m src.cli search "artificial intelligence"
```

## Detailed Installation

### Step 1: Python Environment Setup

We recommend using a virtual environment to isolate dependencies:

#### Using venv (built-in)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

#### Using conda

```bash
# Create conda environment
conda create -n ir-system python=3.9
conda activate ir-system
```

### Step 2: Install Dependencies

Install all required Python packages:

```bash
pip install -r requirements.txt
```

This will install:
- **NLP Libraries**: spaCy, NLTK
- **ML Libraries**: scikit-learn, sentence-transformers
- **IR Libraries**: rank-bm25, faiss-cpu
- **Testing**: pytest, hypothesis
- **UI**: streamlit, click
- **Utilities**: pandas, numpy, pyyaml

### Step 3: Download Pre-trained Models

Run the automated setup script:

```bash
python scripts/download_models.py
```

This script will:
1. Verify all dependencies are installed
2. Create necessary directory structure
3. Download spaCy English model (en_core_web_sm)
4. Download NLTK data packages
5. Download sentence-transformers model (all-MiniLM-L6-v2)

#### Advanced Options

Download a larger spaCy model for better accuracy:

```bash
python scripts/download_models.py --model-size md
```

Use a different embedding model:

```bash
python scripts/download_models.py --embedding-model all-mpnet-base-v2
```

Available spaCy model sizes:
- `sm` (small, ~12MB) - Fast, good for most use cases
- `md` (medium, ~40MB) - Better accuracy
- `lg` (large, ~560MB) - Best accuracy, slower

Popular embedding models:
- `all-MiniLM-L6-v2` (default) - Fast, 384 dimensions
- `all-mpnet-base-v2` - Higher quality, 768 dimensions
- `paraphrase-multilingual-MiniLM-L12-v2` - Multilingual support

### Step 4: Create Sample Data

Generate sample articles for testing:

```bash
python scripts/create_sample_data.py
```

This creates:
- `data/raw/sample_articles.csv` - 50 sample news articles (CSV format)
- `data/raw/sample_articles.json` - Same articles in JSON format
- `data/raw/test_queries.json` - 10 test queries
- `data/raw/relevance_judgments.json` - Relevance judgments for evaluation

Generate more articles:

```bash
python scripts/create_sample_data.py --num-articles 100
```

### Step 5: Configuration (Optional)

The system uses default configuration from `config/default_config.yaml`. To customize:

1. Copy the default configuration:
   ```bash
   cp config/default_config.yaml config/my_config.yaml
   ```

2. Edit `config/my_config.yaml` to adjust:
   - Preprocessing options
   - Index parameters
   - Hybrid ranking weights
   - Evaluation metrics

3. Use your configuration:
   ```bash
   python -m src.cli --config config/my_config.yaml search "query"
   ```

See [CONFIGURATION.md](docs/CONFIGURATION.md) for detailed configuration options.

## Verification

### Run Tests

Verify the installation by running the test suite:

```bash
# Run all tests
pytest

# Run with verbose output
pytest -v

# Run with coverage report
pytest --cov=src --cov-report=html

# Run specific test categories
pytest -m unit          # Unit tests only
pytest -m property      # Property-based tests only
pytest -m integration   # Integration tests only
```

All tests should pass. If any tests fail, see the [Troubleshooting](#troubleshooting) section.

### Quick Functionality Check

Test basic functionality:

```bash
# 1. Ingest sample data
python -m src.cli ingest data/raw/sample_articles.csv

# 2. Build indices
python -m src.cli index

# 3. Run a search
python -m src.cli search "artificial intelligence" --strategy hybrid

# 4. Try the web interface
streamlit run src/web_interface.py
```

## Troubleshooting

### Common Issues

#### Issue: "ModuleNotFoundError: No module named 'X'"

**Solution**: Ensure all dependencies are installed:
```bash
pip install -r requirements.txt
```

#### Issue: spaCy model download fails

**Solution**: Download manually:
```bash
python -m spacy download en_core_web_sm
```

#### Issue: NLTK data not found

**Solution**: Download NLTK data manually:
```python
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('punkt')
nltk.download('omw-1.4')
```

#### Issue: FAISS installation fails on Windows

**Solution**: Install using conda:
```bash
conda install -c conda-forge faiss-cpu
```

#### Issue: Out of memory during indexing

**Solution**: 
1. Reduce batch size in configuration
2. Use smaller embedding model
3. Process documents in batches
4. Increase system RAM or use swap space

#### Issue: Slow embedding generation

**Solution**:
1. Use GPU version: `pip install faiss-gpu` (requires CUDA)
2. Use smaller embedding model (all-MiniLM-L6-v2)
3. Reduce number of documents
4. Enable batch processing

### Getting Help

If you encounter issues not covered here:

1. Check the [documentation](docs/)
2. Review [GitHub Issues](https://github.com/your-repo/issues)
3. Run with debug logging:
   ```bash
   python -m src.cli --log-level DEBUG search "query"
   ```

## Next Steps

After successful installation:

1. **Read the Documentation**:
   - [CLI Usage Guide](docs/CLI_USAGE.md)
   - [Web Interface Guide](docs/WEB_INTERFACE_USAGE.md)
   - [Configuration Guide](docs/CONFIGURATION.md)

2. **Try Different Retrieval Strategies**:
   ```bash
   python -m src.cli search "query" --strategy boolean
   python -m src.cli search "query" --strategy tfidf
   python -m src.cli search "query" --strategy bm25
   python -m src.cli search "query" --strategy embedding
   python -m src.cli search "query" --strategy hybrid
   ```

3. **Evaluate Performance**:
   ```bash
   python -m src.cli evaluate --queries-file data/raw/test_queries.json
   ```

4. **Use Your Own Data**:
   - Prepare your articles in CSV or JSON format
   - Follow the schema in sample data
   - Ingest and index your data

## Uninstallation

To remove the system:

```bash
# Deactivate virtual environment
deactivate  # or: conda deactivate

# Remove virtual environment
rm -rf venv  # or: conda env remove -n ir-system

# Remove downloaded models (optional)
rm -rf ~/.cache/huggingface
rm -rf ~/nltk_data
```

## License

This project is licensed under the MIT License. See LICENSE file for details.
