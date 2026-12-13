"""Etape 1 : Loading. Chargement des documents du corpus."""
from pathlib import Path

import pymupdf

from src.config import CORPUS_DIR

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


def _ocr_page(page) -> str:
    """OCR d'une page image (PDF scanne). Necessite Tesseract installe ; sinon renvoie ""."""
    try:
        textpage = page.get_textpage_ocr(language="fra+eng", dpi=300, full=True)
        return page.get_text("text", textpage=textpage, sort=True)
    except Exception:
        return ""


def load_pdf(path: Path) -> list[dict]:
    """Extrait le texte de chaque page d'un PDF avec PyMuPDF.

    Retourne une liste de dicts {"text", "source", "page", "has_images"}
    (page numerotee a partir de 1). Si une page n'a pas de couche texte
    (PDF scanne / imprime en image), on tente un OCR.
    """
    pages = []
    with pymupdf.open(path) as doc:
        for page_number, page in enumerate(doc, start=1):
            # sort=True : lit le texte dans l'ordre visuel (haut -> bas, gauche -> droite)
            text = page.get_text("text", sort=True)
            if not text.strip():
                text = page.get_text("text")
            has_images = bool(page.get_images(full=True))
            if not text.strip() and has_images:
                text = _ocr_page(page)
            pages.append({"text": text, "source": path.name, "page": page_number,
                          "has_images": has_images})
    return pages


def load_text_file(path: Path) -> list[dict]:
    """Charge un fichier .txt ou .md comme une seule page."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [{"text": text, "source": path.name, "page": 1}]


def load_documents(corpus_dir: Path = CORPUS_DIR) -> list[dict]:
    """Charge chaque page des PDF (et fichiers .txt/.md) du corpus.

    Retourne une liste de dicts : {"text", "source", "page"}.
    """
    corpus_dir = Path(corpus_dir)
    files = sorted(p for p in corpus_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise FileNotFoundError(
            f"Aucun document trouve dans {corpus_dir}. Copiez vos PDF dans ce dossier."
        )

    pages = []
    for path in files:
        if path.suffix.lower() == ".pdf":
            pages.extend(load_pdf(path))
        else:
            pages.extend(load_text_file(path))
    return pages
