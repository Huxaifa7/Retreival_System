"""
Embedding index module for the Enhanced IR System.

This module provides an embedding-based index implementation for semantic
document retrieval using sentence-transformers and FAISS for efficient
similarity search.
"""

import pickle
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from src.models import ProcessedDocument


class EmbeddingIndex:
    """
    Embedding index for semantic document retrieval.
    
    Uses sentence-transformers to generate document embeddings and FAISS
    for efficient k-nearest neighbor similarity search.
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize an empty embedding index.
        
        Args:
            model_name: Name of the sentence-transformers model to use
        """
        self.model_name = model_name
        self.model = None
        self.faiss_index = None
        self.embeddings: Optional[np.ndarray] = None
        self.doc_ids: List[int] = []
        self.doc_id_to_idx: Dict[int, int] = {}
        self.embedding_dim: int = 0
    
    def _load_model(self):
        """Load the sentence-transformers model if not already loaded."""
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def _create_faiss_index(self, embeddings: np.ndarray):
        """
        Create a FAISS index from embeddings.
        
        Args:
            embeddings: Numpy array of embeddings (n_docs x embedding_dim)
        """
        import faiss
        
        # Ensure embeddings are float32 for FAISS
        embeddings = embeddings.astype(np.float32)
        
        # Create a flat L2 index (exact search)
        self.embedding_dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity via inner product
        faiss.normalize_L2(embeddings)
        
        # Add embeddings to the index
        self.faiss_index.add(embeddings)
        self.embeddings = embeddings

    def build(self, documents: List[ProcessedDocument]) -> None:
        """
        Build embedding index from processed documents.
        
        Generates embeddings for all documents using sentence-transformers
        and creates a FAISS index for efficient similarity search.
        
        Args:
            documents: List of ProcessedDocument objects to index
        """
        if not documents:
            self.faiss_index = None
            self.embeddings = None
            self.doc_ids = []
            self.doc_id_to_idx = {}
            return
        
        # Load the model
        self._load_model()
        
        # Store document IDs and create mapping
        self.doc_ids = [doc.id for doc in documents]
        self.doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
        
        # Prepare document texts for embedding
        # Use original article content for semantic representation
        doc_texts = []
        for doc in documents:
            # Combine title and content for better semantic representation
            text = f"{doc.original.title} {doc.original.content}"
            doc_texts.append(text)
        
        # Generate embeddings
        embeddings = self.model.encode(doc_texts, convert_to_numpy=True)
        
        # Create FAISS index
        self._create_faiss_index(embeddings)
    
    def add_embeddings(self, embeddings: np.ndarray, doc_ids: List[int]) -> None:
        """
        Add embeddings for incremental indexing.
        
        Adds new document embeddings to an existing index.
        
        Args:
            embeddings: Numpy array of embeddings to add (n_docs x embedding_dim)
            doc_ids: List of document IDs corresponding to the embeddings
        """
        import faiss
        
        if len(embeddings) != len(doc_ids):
            raise ValueError("Number of embeddings must match number of doc_ids")
        
        # Ensure embeddings are float32
        embeddings = embeddings.astype(np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        # If no index exists, create one
        if self.faiss_index is None:
            self.embedding_dim = embeddings.shape[1]
            self.faiss_index = faiss.IndexFlatIP(self.embedding_dim)
            self.embeddings = embeddings
            self.doc_ids = list(doc_ids)
            self.doc_id_to_idx = {doc_id: idx for idx, doc_id in enumerate(self.doc_ids)}
            self.faiss_index.add(embeddings)
        else:
            # Add to existing index
            start_idx = len(self.doc_ids)
            self.faiss_index.add(embeddings)
            
            # Update document ID mappings
            for i, doc_id in enumerate(doc_ids):
                self.doc_id_to_idx[doc_id] = start_idx + i
                self.doc_ids.append(doc_id)
            
            # Concatenate embeddings
            self.embeddings = np.vstack([self.embeddings, embeddings])
    
    def get_embedding(self, doc_id: int) -> Optional[np.ndarray]:
        """
        Retrieve the embedding for a document.
        
        Args:
            doc_id: Document identifier
            
        Returns:
            Embedding vector as numpy array, or None if document not found
        """
        if doc_id not in self.doc_id_to_idx or self.embeddings is None:
            return None
        
        idx = self.doc_id_to_idx[doc_id]
        return self.embeddings[idx].copy()
    
    def encode_query(self, query_text: str) -> np.ndarray:
        """
        Encode a query text into an embedding vector.
        
        Args:
            query_text: Query string to encode
            
        Returns:
            Embedding vector as numpy array
        """
        import faiss
        
        self._load_model()
        
        # Generate embedding
        embedding = self.model.encode([query_text], convert_to_numpy=True)
        embedding = embedding.astype(np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embedding)
        
        return embedding[0]

    def search(self, query_embedding: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        """
        Search for k-nearest neighbor documents.
        
        Computes cosine similarity between the query embedding and all
        document embeddings, returning the top-k most similar documents.
        
        Args:
            query_embedding: Query embedding vector
            k: Number of top results to return
            
        Returns:
            List of (doc_id, score) tuples sorted by score descending
        """
        import faiss
        
        if self.faiss_index is None or self.faiss_index.ntotal == 0:
            return []
        
        # Ensure query is 2D and float32
        query = query_embedding.reshape(1, -1).astype(np.float32)
        
        # Normalize query for cosine similarity
        faiss.normalize_L2(query)
        
        # Limit k to number of documents
        k = min(k, self.faiss_index.ntotal)
        
        # Search the index
        scores, indices = self.faiss_index.search(query, k)
        
        # Convert to list of (doc_id, score) tuples
        results = []
        for i in range(len(indices[0])):
            idx = indices[0][i]
            if idx >= 0 and idx < len(self.doc_ids):  # Valid index
                doc_id = self.doc_ids[idx]
                score = float(scores[0][i])
                results.append((doc_id, score))
        
        return results
    
    def search_by_text(self, query_text: str, k: int = 10) -> List[Tuple[int, float]]:
        """
        Search for documents similar to a query text.
        
        Convenience method that encodes the query and performs search.
        
        Args:
            query_text: Query string
            k: Number of top results to return
            
        Returns:
            List of (doc_id, score) tuples sorted by score descending
        """
        query_embedding = self.encode_query(query_text)
        return self.search(query_embedding, k)
    
    def compute_similarity(self, query_embedding: np.ndarray, doc_id: int) -> float:
        """
        Compute cosine similarity between a query embedding and a document.
        
        Args:
            query_embedding: Query embedding vector
            doc_id: Document identifier
            
        Returns:
            Cosine similarity score, or 0.0 if document not found
        """
        import faiss
        
        doc_embedding = self.get_embedding(doc_id)
        
        if doc_embedding is None:
            return 0.0
        
        # Ensure proper shape and type
        query = query_embedding.reshape(1, -1).astype(np.float32)
        doc = doc_embedding.reshape(1, -1).astype(np.float32)
        
        # Normalize for cosine similarity
        faiss.normalize_L2(query)
        faiss.normalize_L2(doc)
        
        # Compute inner product (equals cosine similarity for normalized vectors)
        similarity = np.dot(query[0], doc[0])
        
        return float(similarity)
    
    def save(self, file_path: str) -> None:
        """
        Save the index to disk.
        
        Saves the FAISS index and metadata using pickle.
        
        Args:
            file_path: Path to save the index file
        """
        import faiss
        
        # Create directory if it doesn't exist
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index separately
        faiss_path = str(Path(file_path).with_suffix('.faiss'))
        if self.faiss_index is not None:
            faiss.write_index(self.faiss_index, faiss_path)
        
        # Save metadata
        data = {
            'model_name': self.model_name,
            'embeddings': self.embeddings,
            'doc_ids': self.doc_ids,
            'doc_id_to_idx': self.doc_id_to_idx,
            'embedding_dim': self.embedding_dim,
            'faiss_path': faiss_path
        }
        
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
    
    def load(self, file_path: str) -> None:
        """
        Load the index from disk.
        
        Args:
            file_path: Path to the saved index file
            
        Raises:
            FileNotFoundError: If the index file doesn't exist
        """
        import faiss
        
        if not Path(file_path).exists():
            raise FileNotFoundError(f"Index file not found: {file_path}")
        
        with open(file_path, 'rb') as f:
            data = pickle.load(f)
        
        self.model_name = data['model_name']
        self.embeddings = data['embeddings']
        self.doc_ids = data['doc_ids']
        self.doc_id_to_idx = data['doc_id_to_idx']
        self.embedding_dim = data['embedding_dim']
        
        # Load FAISS index
        faiss_path = data.get('faiss_path')
        if faiss_path and Path(faiss_path).exists():
            self.faiss_index = faiss.read_index(faiss_path)
        else:
            self.faiss_index = None
