"""
Embeddings module — Generates text embeddings using sentence-transformers.
Used for both product catalog indexing and query embedding.
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union

# Global model cache
_model = None


def get_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> SentenceTransformer:
    """Load and cache the sentence-transformers model."""
    global _model
    if _model is None:
        _model = SentenceTransformer(model_name)
    return _model


def generate_embedding(text: str, model: SentenceTransformer = None) -> np.ndarray:
    """Generate embedding for a single text string."""
    if model is None:
        model = get_embedding_model()
    embedding = model.encode(text, normalize_embeddings=True)
    return embedding.astype(np.float32)


def generate_embeddings_batch(texts: List[str], model: SentenceTransformer = None) -> np.ndarray:
    """Generate embeddings for a batch of texts."""
    if model is None:
        model = get_embedding_model()
    embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
    return embeddings.astype(np.float32)


def combine_query_embedding(image_description: str, user_query: str, model: SentenceTransformer = None) -> np.ndarray:
    """
    Combine image description and user query into a single embedding.
    This creates a cross-modal fusion embedding.
    """
    combined_text = f"Product Image Analysis: {image_description}\n\nUser Question: {user_query}"
    return generate_embedding(combined_text, model)


def get_embedding_dimension(model: SentenceTransformer = None) -> int:
    """Get the dimension of the embedding model output."""
    if model is None:
        model = get_embedding_model()
    return model.get_sentence_embedding_dimension()
