"""Etape 4 : Embeddings."""
from src.config import EMBEDDING_MODEL


def get_embedding_model(model_name: str = EMBEDDING_MODEL):
    """Charge (une seule fois) le modele Sentence Transformers."""
    raise NotImplementedError("Phase 2")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Calcule les embeddings normalises d'une liste de textes."""
    raise NotImplementedError("Phase 2")
