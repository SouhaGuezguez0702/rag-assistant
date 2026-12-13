"""Etape 4 : Embeddings."""
from functools import lru_cache

from src.config import EMBEDDING_MODEL


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL):
    """Charge (une seule fois) le modele Sentence Transformers."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def embed_texts(texts: list[str], batch_size: int = 32) -> list[list[float]]:
    """Calcule les embeddings normalises (norme 1, dimension 384) d'une liste de textes."""
    model = get_embedding_model()
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > batch_size,
    )
    return vectors.tolist()
