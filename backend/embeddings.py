import functools
from typing import List
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_DIMENSION = 384

@functools.lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load and cache the sentence-transformers model.
    Using LRU cache so the model is loaded into RAM only once.
    """
    print(f"Loading embedding model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)
    return model

def embed_documents(texts: List[str]) -> List[List[float]]:
    """
    Generate vector embeddings for a list of document text chunks.
    
    Args:
        texts: List of text strings to embed.
        
    Returns:
        List of float vectors (each vector of length 384).
    """
    if not texts:
        return []
    model = get_embedding_model()
    # encode returns numpy array or list of vectors
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.tolist()

def embed_query(text: str) -> List[float]:
    """
    Generate vector embedding for a single search query string.
    
    Args:
        text: Query string.
        
    Returns:
        Float vector of length 384.
    """
    if not text:
        return [0.0] * VECTOR_DIMENSION
    model = get_embedding_model()
    embedding = model.encode(text, convert_to_numpy=True, show_progress_bar=False)
    return embedding.tolist()
