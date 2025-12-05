# Makefile for Enhanced IR System

.PHONY: help install download-models setup quick-start test test-unit test-property test-integration test-coverage clean lint format sample-data ingest index run-cli run-web demo

help:
	@echo "Enhanced IR System - Available Commands"
	@echo "========================================"
	@echo ""
	@echo "Setup Commands:"
	@echo "  install          - Install dependencies"
	@echo "  download-models  - Download required NLP models"
	@echo "  setup            - Complete setup (install + models + data)"
	@echo "  quick-start      - Automated quick start"
	@echo ""
	@echo "Testing Commands:"
	@echo "  test             - Run all tests"
	@echo "  test-unit        - Run unit tests only"
	@echo "  test-property    - Run property-based tests only"
	@echo "  test-integration - Run integration tests only"
	@echo "  test-coverage    - Run tests with coverage report"
	@echo ""
	@echo "Code Quality:"
	@echo "  clean            - Remove generated files"
	@echo "  lint             - Run code linting"
	@echo "  format           - Format code"
	@echo ""
	@echo "Data Commands:"
	@echo "  sample-data      - Create sample data"
	@echo "  ingest           - Ingest sample articles"
	@echo "  index            - Build indices"
	@echo ""
	@echo "Running:"
	@echo "  run-cli          - Show CLI help"
	@echo "  run-web          - Run web interface"
	@echo "  demo             - Run demo with sample data"

install:
	pip install -r requirements.txt

download-models:
	python scripts/download_models.py

setup: install download-models sample-data
	@echo ""
	@echo "Setup complete! Run 'make demo' to try the system."

quick-start:
	python scripts/quick_start.py

test:
	pytest

test-unit:
	pytest -m unit

test-property:
	pytest -m property

test-integration:
	pytest -m integration

test-coverage:
	pytest --cov=src --cov-report=html --cov-report=term
	@echo ""
	@echo "Coverage report generated in htmlcov/index.html"

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".hypothesis" -exec rm -rf {} +
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type f -name ".coverage" -delete
	@echo "Clean complete!"

lint:
	flake8 src tests

format:
	black src tests

sample-data:
	python scripts/create_sample_data.py

ingest:
	python -m src.cli ingest data/raw/sample_articles.csv

index:
	python -m src.cli index

run-cli:
	@echo "CLI Help:"
	@echo ""
	python -m src.cli --help
	@echo ""
	@echo "Example: python -m src.cli search 'artificial intelligence'"

run-web:
	@echo "Starting web interface at http://localhost:8501"
	streamlit run src/web_interface.py

demo: ingest index
	@echo ""
	@echo "Running demo searches..."
	@echo ""
	@echo "1. Boolean search:"
	python -m src.cli search "artificial intelligence" --strategy boolean --top-k 3
	@echo ""
	@echo "2. BM25 search:"
	python -m src.cli search "climate change" --strategy bm25 --top-k 3
	@echo ""
	@echo "3. Hybrid search:"
	python -m src.cli search "machine learning" --strategy hybrid --top-k 3
	@echo ""
	@echo "Demo complete!"
