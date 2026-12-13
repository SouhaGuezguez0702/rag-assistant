"""Etape 2 : Parsing & Preprocessing. Nettoyage du texte extrait."""
import re
import unicodedata

# Lignes ajoutees par le navigateur lors de l'impression en PDF
# (date/heure en en-tete, URL et compteur de pages "1/5" en pied de page).
_DATE_TIME_LINE = re.compile(r"^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}(,?\s+\d{1,2}:\d{2}(\s*[AP]M)?)?\b.*$",
                             re.IGNORECASE)
_PAGE_COUNTER_LINE = re.compile(r"^\s*(page\s*)?\d+\s*(/|sur|of)\s*\d+\s*$", re.IGNORECASE)
_URL = re.compile(r"(https?://|www\.)\S+", re.IGNORECASE)

# Elements de navigation / menus des sites (UNESCO, Wikipedia) sans valeur informative
_MENU_LINES = {
    "menu", "search", "rechercher", "home", "accueil", "english", "français", "francais",
    "share", "partager", "print", "imprimer", "login", "log in", "sign in", "connexion",
    "se connecter", "créer un compte", "modifier", "modifier le code", "voir l'historique",
    "lire", "article", "discussion", "outils", "sommaire", "masquer", "afficher",
    "navigation", "contribuer", "faire un don", "langues", "liens", "top", "↑", "back to top",
    "retour en haut", "read more", "lire la suite", "subscribe", "newsletter", "cookies",
}

# Renvois de notes type Wikipedia : [1], [12], [a], [réf. nécessaire]
_REFERENCE_MARKS = re.compile(r"\[(\d+|[a-z]|réf\. nécessaire|modifier|modifier le code)\]",
                              re.IGNORECASE)


def _is_noise_line(line: str) -> bool:
    """Indique si une ligne est un en-tete/pied de page du navigateur ou un element de menu."""
    stripped = line.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if lower in _MENU_LINES:
        return True
    if _PAGE_COUNTER_LINE.match(stripped):
        return True
    if _DATE_TIME_LINE.match(stripped) and len(stripped) < 120:
        return True
    # ligne constituee d'une URL seule, ou d'une URL + compteur de pages (pied de page)
    without_url = _URL.sub("", stripped).strip()
    if _URL.search(stripped) and (not without_url or _PAGE_COUNTER_LINE.match(without_url)):
        return True
    return False


def clean_text(text: str) -> str:
    """Nettoie le texte d'une page (en-tetes/pieds de page du navigateur, URLs, menus,
    renvois de notes, cesures, espaces, caracteres parasites)."""
    text = unicodedata.normalize("NFC", text)
    # caracteres invisibles / parasites
    text = text.replace("­", "").replace("﻿", "").replace("​", "")
    text = text.replace(" ", " ").replace("\t", " ")

    lines = [line for line in text.splitlines() if not _is_noise_line(line)]
    text = "\n".join(lines)

    text = _URL.sub("", text)
    text = _REFERENCE_MARKS.sub("", text)
    # mots coupes en fin de ligne : "patri-\nmoine" -> "patrimoine"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # espaces multiples
    text = re.sub(r"[ ]{2,}", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    # retours a la ligne simples a l'interieur d'un paragraphe -> espace
    text = re.sub(r"(?<![.!?:;\n])\n(?!\n)", " ", text)
    # au plus une ligne vide entre deux paragraphes
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def preprocess_documents(pages: list[dict], min_chars: int = 30) -> list[dict]:
    """Applique clean_text a toutes les pages et retire les pages vides ou quasi vides."""
    cleaned = []
    for page in pages:
        text = clean_text(page["text"])
        if len(text) >= min_chars:
            cleaned.append({**page, "text": text})
    return cleaned
