"""Etape 6 : Retrieval."""
from src.config import TOP_K


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Vectorise la question et retourne les Top-k chunks avec score et metadonnees."""
    raise NotImplementedError("Phase 3")
