import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
DEFAULT_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "ai-study-assistant")
DEFAULT_NAMESPACE = os.getenv("PINECONE_NAMESPACE", "default")
EMBEDDING_DIMENSION = 384  # sentence-transformers/all-MiniLM-L6-v2 dimension

def get_pinecone_client(api_key: Optional[str] = None) -> Optional[Pinecone]:
    """
    Initialize and return Pinecone client.
    """
    key = api_key or os.getenv("PINECONE_API_KEY", "")
    if not key or key.startswith("your_"):
        return None
    try:
        return Pinecone(api_key=key)
    except Exception as e:
        print(f"Error initializing Pinecone client: {e}")
        return None

def create_index_if_needed(
    client: Optional[Pinecone] = None,
    index_name: str = DEFAULT_INDEX_NAME,
    dimension: int = EMBEDDING_DIMENSION,
    metric: str = "cosine"
) -> bool:
    """
    Ensure the Pinecone index exists. Create serverless index if missing.
    """
    pc = client or get_pinecone_client()
    if not pc:
        return False

    try:
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        if index_name not in existing_indexes:
            print(f"Creating Pinecone index '{index_name}' with dimension {dimension}...")
            pc.create_index(
                name=index_name,
                dimension=dimension,
                metric=metric,
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )
        return True
    except Exception as e:
        print(f"Error creating Pinecone index '{index_name}': {e}")
        return False

def upsert_documents(
    chunks: List[Dict[str, Any]],
    embeddings: List[List[float]],
    api_key: Optional[str] = None,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE,
    batch_size: int = 100
) -> Dict[str, Any]:
    """
    Upsert document chunks and vector embeddings into Pinecone.
    """
    pc = get_pinecone_client(api_key)
    if not pc:
        return {"success": False, "error": "Pinecone API key is missing or invalid."}

    if not create_index_if_needed(pc, index_name):
        return {"success": False, "error": f"Failed to verify or create Pinecone index '{index_name}'."}

    try:
        index = pc.Index(index_name)
        vectors = []

        for chunk, embedding in zip(chunks, embeddings):
            vectors.append({
                "id": chunk["chunk_id"],
                "values": embedding,
                "metadata": {
                    "text": chunk["text"],
                    "source": chunk["source"],
                    "page": int(chunk["page"]),
                    "chunk_id": chunk["chunk_id"]
                }
            })

        # Batch upsert
        total_upserted = 0
        for i in range(0, len(vectors), batch_size):
            batch = vectors[i:i + batch_size]
            index.upsert(vectors=batch, namespace=namespace)
            total_upserted += len(batch)

        return {
            "success": True,
            "upserted_count": total_upserted,
            "error": None
        }

    except Exception as e:
        return {"success": False, "error": f"Pinecone upsert failed: {str(e)}"}

def search_documents(
    query_embedding: List[float],
    top_k: int = 4,
    api_key: Optional[str] = None,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE,
    filter_metadata: Optional[Dict[str, Any]] = None
) -> List[Dict[str, Any]]:
    """
    Perform semantic vector similarity search against Pinecone index.
    
    Returns list of matches: [
        {
            "score": float,
            "text": str,
            "source": str,
            "page": int,
            "chunk_id": str
        }, ...
    ]
    """
    pc = get_pinecone_client(api_key)
    if not pc:
        return []

    try:
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        if index_name not in existing_indexes:
            return []

        index = pc.Index(index_name)
        response = index.query(
            vector=query_embedding,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
            filter=filter_metadata
        )

        results = []
        for match in response.get("matches", []):
            metadata = match.get("metadata", {})
            results.append({
                "score": float(match.get("score", 0.0)),
                "text": metadata.get("text", ""),
                "source": metadata.get("source", "Unknown"),
                "page": int(metadata.get("page", 1)),
                "chunk_id": metadata.get("chunk_id", match.get("id", ""))
            })

        return results

    except Exception as e:
        print(f"Pinecone query search error: {e}")
        return []

def delete_document(
    source_filename: str,
    api_key: Optional[str] = None,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE
) -> bool:
    """
    Delete all vector embeddings originating from a specific source file.
    """
    pc = get_pinecone_client(api_key)
    if not pc:
        return False

    try:
        index = pc.Index(index_name)
        index.delete(
            filter={"source": {"$eq": source_filename}},
            namespace=namespace
        )
        return True
    except Exception as e:
        print(f"Error deleting document vectors for '{source_filename}': {e}")
        return False

def delete_namespace(
    api_key: Optional[str] = None,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE
) -> bool:
    """
    Clear all vector embeddings inside a specific namespace.
    """
    pc = get_pinecone_client(api_key)
    if not pc:
        return False

    try:
        index = pc.Index(index_name)
        index.delete(delete_all=True, namespace=namespace)
        return True
    except Exception as e:
        print(f"Error clearing namespace '{namespace}': {e}")
        return False

def get_stats(
    api_key: Optional[str] = None,
    index_name: str = DEFAULT_INDEX_NAME,
    namespace: str = DEFAULT_NAMESPACE
) -> Dict[str, Any]:
    """
    Get index vector statistics and document metrics.
    """
    pc = get_pinecone_client(api_key)
    if not pc:
        return {"connected": False, "total_vectors": 0, "namespace_vectors": 0}

    try:
        existing_indexes = [idx.name for idx in pc.list_indexes()]
        if index_name not in existing_indexes:
            return {"connected": True, "total_vectors": 0, "namespace_vectors": 0}

        index = pc.Index(index_name)
        stats = index.describe_index_stats()
        
        namespaces_info = stats.get("namespaces", {})
        ns_info = namespaces_info.get(namespace, {})
        ns_count = ns_info.get("vector_count", 0) if isinstance(ns_info, dict) else getattr(ns_info, "vector_count", 0)

        total_vectors = stats.get("total_vector_count", 0)

        return {
            "connected": True,
            "total_vectors": total_vectors,
            "namespace_vectors": ns_count
        }

    except Exception as e:
        print(f"Error getting Pinecone stats: {e}")
        return {"connected": False, "total_vectors": 0, "namespace_vectors": 0, "error": str(e)}
