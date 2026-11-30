"""Etape 1 : Loading. Chargement des documents du corpus."""
from pathlib import Path

from src.config import CORPUS_DIR


def load_documents(corpus_dir: Path = CORPUS_DIR) -> list[dict]:
    """Charge chaque page des PDF (et fichiers .txt/.md) du corpus.

    Retourne une liste de dicts : {"text", "source", "page"}.
    A implementer en phase 1 (PyMuPDF).
    """
    raise NotImplementedError("Phase 1")
