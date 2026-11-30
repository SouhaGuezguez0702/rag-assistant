"""Etape 2 : Parsing & Preprocessing. Nettoyage du texte extrait."""


def clean_text(text: str) -> str:
    """Nettoie le texte d'une page (cesures, espaces, en-tetes, caracteres parasites).

    A implementer en phase 1.
    """
    raise NotImplementedError("Phase 1")


def preprocess_documents(pages: list[dict]) -> list[dict]:
    """Applique clean_text a toutes les pages et retire les pages vides."""
    raise NotImplementedError("Phase 1")
