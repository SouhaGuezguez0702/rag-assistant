"""Etape 5 : Indexing & Storage (ChromaDB persistant)."""
import chromadb

from src.config import COLLECTION_NAME, VECTOR_DB_DIR
from src.embeddings import embed_texts


def get_client():
    """Ouvre la base Chroma persistante stockee dans le dossier vector_db/."""
    return chromadb.PersistentClient(path=str(VECTOR_DB_DIR))


def get_collection():
    """Ouvre la collection Chroma persistante (distance cosinus, index HNSW)."""
    return get_client().get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def reset_collection():
    """Supprime puis recree la collection (re-indexation complete sans doublons)."""
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # la collection n'existait pas encore
    return get_collection()


def build_index(chunks: list[dict], batch_size: int = 64) -> int:
    """Calcule les embeddings des chunks et les indexe. Retourne le nombre de vecteurs."""
    collection = reset_collection()
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        texts = [c["text"] for c in batch]
        collection.add(
            ids=[f"{c['source']}-p{c['page']}-c{c['chunk_id']}" for c in batch],
            documents=texts,
            embeddings=embed_texts(texts),
            metadatas=[{"source": c["source"], "page": c["page"], "chunk_id": c["chunk_id"]}
                       for c in batch],
        )
    return collection.count()
