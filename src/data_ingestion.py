"""
Data ingestion module for the Enhanced Information Retrieval System.

This module handles loading, validating, and storing news articles from various file formats.
"""

import csv
import json
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from src.models import Article


class DataIngestion:
    """
    Handles data ingestion from local files with validation and deduplication.
    """
    
    def __init__(self):
        """Initialize the DataIngestion instance."""
        self.seen_hashes = set()
    
    def _compute_content_hash(self, content: str) -> str:
        """
        Compute SHA-256 hash of content for duplicate detection.
        
        Args:
            content: Text content to hash
            
        Returns:
            Hexadecimal hash string
        """
        return hashlib.sha256(content.encode('utf-8')).hexdigest()
    
    def _handle_encoding(self, file_path: str) -> str:
        """
        Read file with encoding error handling using fallback strategies.
        
        Args:
            file_path: Path to the file to read
            
        Returns:
            File content as string
            
        Raises:
            IOError: If file cannot be read with any encoding
        """
        encodings = ['utf-8', 'latin-1', 'cp1252']
        
        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue
            except Exception as e:
                raise IOError(f"Error reading file {file_path}: {e}")
        
        # Last resort: ignore errors
        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                print(f"Warning: Some characters in {file_path} could not be decoded and were ignored")
                return content
        except Exception as e:
            raise IOError(f"Failed to read file {file_path} with all encoding strategies: {e}")
    
    def _validate_article(self, article_data: Dict[str, Any]) -> bool:
        """
        Validate that article has required fields.
        
        Args:
            article_data: Dictionary containing article data
            
        Returns:
            True if article is valid, False otherwise
        """
        # Check if essential fields exist (can be empty strings)
        required_fields = ['title', 'content']
        return all(field in article_data for field in required_fields)
    
    def _handle_missing_values(self, article_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle missing values by providing defaults.
        
        Args:
            article_data: Dictionary containing article data
            
        Returns:
            Article data with defaults for missing values
        """
        defaults = {
            'title': '',
            'content': '',
            'metadata': {}
        }
        
        # Fill in missing values with defaults
        for key, default_value in defaults.items():
            if key not in article_data or article_data[key] is None:
                article_data[key] = default_value
        
        return article_data
    
    def _is_duplicate(self, content: str) -> bool:
        """
        Check if content is a duplicate based on hash.
        
        Args:
            content: Article content to check
            
        Returns:
            True if duplicate, False otherwise
        """
        content_hash = self._compute_content_hash(content)
        if content_hash in self.seen_hashes:
            return True
        self.seen_hashes.add(content_hash)
        return False
    
    def load_articles(self, file_path: str, format: str = 'auto', skip_dedup: bool = False) -> List[Article]:
        """
        Load articles from CSV or JSON file.
        
        Args:
            file_path: Path to the file containing articles
            format: File format ('csv', 'json', or 'auto' to detect from extension)
            skip_dedup: If True, skip deduplication (useful when loading saved data)
            
        Returns:
            List of Article objects
            
        Raises:
            ValueError: If format is unsupported or file format is invalid
            IOError: If file cannot be read
        """
        path = Path(file_path)
        
        if not path.exists():
            raise IOError(f"File not found: {file_path}")
        
        # Auto-detect format from extension
        if format == 'auto':
            extension = path.suffix.lower()
            if extension == '.csv':
                format = 'csv'
            elif extension == '.json':
                format = 'json'
            else:
                raise ValueError(f"Cannot auto-detect format for extension: {extension}")
        
        # Reset seen hashes for this load operation
        self.seen_hashes = set()
        
        if format == 'csv':
            return self._load_csv(file_path, skip_dedup=skip_dedup)
        elif format == 'json':
            return self._load_json(file_path, skip_dedup=skip_dedup)
        else:
            raise ValueError(f"Unsupported format: {format}")
    
    def _load_csv(self, file_path: str, skip_dedup: bool = False) -> List[Article]:
        """
        Load articles from CSV file.
        
        Args:
            file_path: Path to CSV file
            skip_dedup: If True, skip deduplication
            
        Returns:
            List of Article objects
        """
        articles = []
        content = self._handle_encoding(file_path)
        
        # Parse CSV from string
        lines = content.splitlines()
        reader = csv.DictReader(lines)
        
        article_id = 0
        for row in reader:
            try:
                # Handle missing values
                article_data = self._handle_missing_values(dict(row))
                
                # Validate article
                if not self._validate_article(article_data):
                    print(f"Warning: Skipping invalid article at row {article_id}")
                    continue
                
                # Check for duplicates (unless skipping)
                if not skip_dedup and self._is_duplicate(article_data['content']):
                    print(f"Warning: Skipping duplicate article at row {article_id}")
                    continue
                
                # Extract metadata (all fields except title, content, id, raw_text)
                metadata = {k: v for k, v in article_data.items() 
                           if k not in ['title', 'content', 'id', 'raw_text']}
                
                # Get raw_text if it exists, otherwise create it
                if 'raw_text' in article_data:
                    raw_text = article_data['raw_text']
                else:
                    raw_text = f"{article_data['title']}\n\n{article_data['content']}"
                
                # Create Article object
                article = Article(
                    id=article_id,
                    title=article_data['title'],
                    content=article_data['content'],
                    metadata=metadata,
                    raw_text=raw_text
                )
                articles.append(article)
                article_id += 1
                
            except Exception as e:
                print(f"Warning: Error processing row {article_id}: {e}")
                continue
        
        return articles
    
    def _load_json(self, file_path: str, skip_dedup: bool = False) -> List[Article]:
        """
        Load articles from JSON file.
        
        Args:
            file_path: Path to JSON file
            skip_dedup: If True, skip deduplication
            
        Returns:
            List of Article objects
        """
        articles = []
        content = self._handle_encoding(file_path)
        
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON format in {file_path}: {e}")
        
        # Handle both list of articles and single article
        if isinstance(data, dict):
            data = [data]
        elif not isinstance(data, list):
            raise ValueError(f"JSON must contain an object or array of objects")
        
        article_id = 0
        for item in data:
            try:
                # Handle missing values
                article_data = self._handle_missing_values(item)
                
                # Validate article
                if not self._validate_article(article_data):
                    print(f"Warning: Skipping invalid article at index {article_id}")
                    continue
                
                # Check for duplicates (unless skipping)
                if not skip_dedup and self._is_duplicate(article_data['content']):
                    print(f"Warning: Skipping duplicate article at index {article_id}")
                    continue
                
                # Extract metadata - handle both nested and flat formats
                if 'metadata' in article_data and isinstance(article_data['metadata'], dict):
                    # Already has metadata field (from saved JSON)
                    metadata = article_data['metadata']
                else:
                    # Extract metadata from other fields
                    metadata = {k: v for k, v in article_data.items() 
                               if k not in ['title', 'content', 'id', 'raw_text']}
                
                # Get raw_text if it exists, otherwise create it
                if 'raw_text' in article_data:
                    raw_text = article_data['raw_text']
                else:
                    raw_text = f"{article_data['title']}\n\n{article_data['content']}"
                
                # Create Article object
                article = Article(
                    id=article_id,
                    title=article_data['title'],
                    content=article_data['content'],
                    metadata=metadata,
                    raw_text=raw_text
                )
                articles.append(article)
                article_id += 1
                
            except Exception as e:
                print(f"Warning: Error processing item {article_id}: {e}")
                continue
        
        return articles
    
    def remove_duplicates(self, articles: List[Article]) -> List[Article]:
        """
        Remove duplicate articles based on content hash.
        
        Args:
            articles: List of articles to deduplicate
            
        Returns:
            List of unique articles
        """
        unique_articles = []
        seen_hashes = set()
        
        for article in articles:
            content_hash = self._compute_content_hash(article.content)
            if content_hash not in seen_hashes:
                seen_hashes.add(content_hash)
                unique_articles.append(article)
        
        return unique_articles
    
    def save_raw_data(self, articles: List[Article], output_path: str) -> None:
        """
        Save articles to JSON format for reproducibility.
        
        Args:
            articles: List of articles to save
            output_path: Path to output JSON file
        """
        # Convert articles to dictionaries
        articles_data = []
        for article in articles:
            article_dict = {
                'id': article.id,
                'title': article.title,
                'content': article.content,
                'metadata': article.metadata,
                'raw_text': article.raw_text
            }
            articles_data.append(article_dict)
        
        # Ensure output directory exists
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Write to JSON file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(articles_data, f, indent=2, ensure_ascii=False)
