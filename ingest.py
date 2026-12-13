"""Ingestion : etapes 1 a 5 (chargement -> indexation).

Usage : python ingest.py
"""
from collections import Counter

from src.chunking import chunk_documents
from src.config import CHUNK_OVERLAP, CHUNK_SIZE, CORPUS_DIR, EMBEDDING_MODEL, VECTOR_DB_DIR
from src.loader import load_documents
from src.preprocessing import preprocess_documents
from src.vector_store import build_index


def main() -> None:
    print(f"[1/5] Loading : lecture des documents de {CORPUS_DIR}")
    pages = load_documents()
    for source, n in sorted(Counter(p["source"] for p in pages).items()):
        print(f"      - {source} : {n} pages")
    print(f"      Total : {len(pages)} pages")

    print("[2/5] Preprocessing : nettoyage du texte")
    pages = preprocess_documents(pages)
    print(f"      {len(pages)} pages non vides apres nettoyage")

    print(f"[3/5] Chunking : taille {CHUNK_SIZE} caracteres, chevauchement {CHUNK_OVERLAP}")
    chunks = chunk_documents(pages)
    print(f"      {len(chunks)} chunks crees")
    if chunks:
        print(f"      Exemple : [{chunks[0]['source']}, p. {chunks[0]['page']}] "
              f"{chunks[0]['text'][:150]}...")

    print(f"[4/5] Embeddings : modele {EMBEDDING_MODEL}")
    print(f"[5/5] Indexing : ChromaDB persistant dans {VECTOR_DB_DIR}")
    count = build_index(chunks)
    print(f"Termine : {count} vecteurs indexes dans la collection.")


if __name__ == "__main__":
    main()
