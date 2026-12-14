"""Etape 6 : Retrieval. Recherche semantique des chunks les plus proches de la question."""
from src.config import SIMILARITY_THRESHOLD, TOP_K
from src.embeddings import embed_texts
from src.vector_store import get_collection


def retrieve(question: str, top_k: int = TOP_K) -> list[dict]:
    """Vectorise la question et retourne les Top-k chunks avec score et metadonnees.

    Chaque resultat est un dict {"text", "source", "page", "chunk_id", "score"}.
    La collection utilise la distance cosinus : score = 1 - distance
    (1 = sens identique, 0 = aucun rapport). Resultats tries du plus au moins pertinent.
    """
    collection = get_collection()
    if collection.count() == 0:
        raise RuntimeError("La base vectorielle est vide. Lancez d'abord : py ingest.py")

    query_vector = embed_texts([question])[0]
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for text, meta, distance in zip(results["documents"][0],
                                    results["metadatas"][0],
                                    results["distances"][0]):
        chunks.append({
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "chunk_id": meta["chunk_id"],
            "score": round(1 - distance, 4),
        })
    return chunks


def filter_relevant(chunks: list[dict], threshold: float = SIMILARITY_THRESHOLD) -> list[dict]:
    """Garde uniquement les chunks dont la similarite depasse le seuil.

    Si aucun chunk ne passe le seuil, le corpus ne contient pas la reponse :
    le pipeline renvoie alors le message « information insuffisante » sans appeler le LLM.
    """
    return [c for c in chunks if c["score"] >= threshold]
