"""Etape 5 : Indexing & Storage (ChromaDB persistant)."""


def get_collection():
    """Ouvre la collection Chroma persistante (distance cosinus, index HNSW)."""
    raise NotImplementedError("Phase 2")


def build_index(chunks: list[dict]) -> int:
    """Calcule les embeddings des chunks et les indexe. Retourne le nombre de vecteurs."""
    raise NotImplementedError("Phase 2")
