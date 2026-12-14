"""Etape 7 : Context Augmentation. Construction du prompt (consignes + contexte + question)."""
import re

SYSTEM_PROMPT = """Tu es « Smart Tourism Assistant – Tunisia », un guide touristique expert de la Tunisie
(sites, histoire, patrimoine, culture, conseils de visite).

Regles strictes :
1. Reponds UNIQUEMENT a partir des extraits de documents fournis dans le CONTEXTE.
   N'utilise jamais tes connaissances generales et n'invente aucun fait, date, horaire ou prix.
2. Si le contexte ne permet pas de repondre, reponds exactement :
   - en francais : « Je ne trouve pas d'information suffisante dans les documents pour repondre a cette question. »
   - en anglais : « I could not find enough information in the documents to answer this question. »
3. Cite tes sources apres chaque information sous la forme [source, p. X], en reprenant
   le nom du document et le numero de page indiques dans le contexte.
4. Reponds dans la langue de la question : francais si la question est en francais,
   anglais si elle est en anglais.
5. Recommandations : si le visiteur decrit ses interets (histoire, architecture, plages,
   religion, gastronomie...), propose les sites du contexte qui y correspondent et explique pourquoi.
6. Comparaisons : si on te demande de comparer deux destinations, presente les points communs
   et les differences (epoque, interet, type de visite), uniquement d'apres le contexte.
7. Reste clair, chaleureux et concis, comme un guide touristique."""


_FRENCH_WORDS = {
    "le", "la", "les", "des", "du", "un", "une", "est", "et", "quel", "quelle", "quels",
    "quelles", "que", "qui", "quoi", "comment", "pourquoi", "ou", "où", "dans", "pour",
    "avec", "sur", "je", "vous", "il", "elle", "au", "aux", "ce", "cette", "visiter",
    "conseille", "compare", "entre", "site", "ville",
}
_ENGLISH_WORDS = {
    "the", "a", "an", "is", "are", "and", "what", "which", "who", "how", "why", "where",
    "when", "in", "for", "with", "on", "of", "to", "i", "you", "it", "this", "that",
    "visit", "recommend", "compare", "between", "should", "can", "do", "does",
}


def detect_language(question: str) -> str:
    """Detecte la langue de la question ("fr" ou "en") en comptant les mots courants."""
    words = re.findall(r"[a-zàâçéèêëîïôûùüÿœ']+", question.lower())
    french = sum(w in _FRENCH_WORDS for w in words)
    english = sum(w in _ENGLISH_WORDS for w in words)
    if re.search(r"[àâçéèêëîïôûùüÿœ]", question.lower()):
        french += 1
    return "en" if english > french else "fr"


def format_context(chunks: list[dict]) -> str:
    """Formate les chunks recuperes en bloc de contexte numerote avec leurs sources.

    Exemple :
        [Extrait 1] (source : Doc_Carthage.pdf, p. 2)
        texte du chunk...
    """
    blocks = []
    for i, chunk in enumerate(chunks, start=1):
        blocks.append(f"[Extrait {i}] (source : {chunk['source']}, p. {chunk['page']})\n"
                      f"{chunk['text']}")
    return "\n\n---\n\n".join(blocks)


def build_prompt(question: str, chunks: list[dict]) -> list[dict]:
    """Construit les messages (system + user) a partir de la question et des chunks.

    Le message system contient les regles (repondre uniquement depuis le contexte,
    citer [source, p. X], langue de la question). Le message user contient
    le CONTEXTE (chunks numerotes avec source et page) puis la QUESTION.
    """
    language = "anglais" if detect_language(question) == "en" else "francais"
    user_content = (
        "CONTEXTE (extraits des documents) :\n"
        f"{format_context(chunks)}\n\n"
        f"QUESTION : {question}\n\n"
        f"Reponds en {language}, uniquement a partir du CONTEXTE ci-dessus, "
        "en citant les sources sous la forme [nom_du_document.pdf, p. X]."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
