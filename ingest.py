"""Ingestion : etapes 1 a 5 (chargement -> indexation).

Usage : python ingest.py
"""
from collections import Counter, defaultdict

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
    raw_chars = defaultdict(int)
    image_pages = defaultdict(int)
    for p in pages:
        raw_chars[p["source"]] += len(p["text"].strip())
        image_pages[p["source"]] += bool(p.get("has_images"))
    cleaned = preprocess_documents(pages)
    clean_chars = defaultdict(int)
    for p in cleaned:
        clean_chars[p["source"]] += len(p["text"])
    for source in sorted(raw_chars):
        print(f"      - {source} : {raw_chars[source]} caracteres extraits -> "
              f"{clean_chars[source]} apres nettoyage")
        if raw_chars[source] == 0:
            print(f"        ATTENTION : aucun texte dans {source}. Le PDF contient des images "
                  f"et pas de texte selectionnable ({image_pages[source]} pages avec images).")
            print("        -> Re-imprimez la page web avec Ctrl+P, Destination "
                  "\"Enregistrer au format PDF\" (pas \"Microsoft Print to PDF\"),")
            print("           ou installez Tesseract pour activer l'OCR.")
        elif clean_chars[source] == 0:
            print(f"        ATTENTION : le nettoyage a supprime tout le texte de {source}.")
    pages = cleaned
    print(f"      {len(pages)} pages non vides apres nettoyage")
    if not pages:
        raise SystemExit("Arret : aucun texte exploitable dans le corpus (voir messages ci-dessus).")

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
