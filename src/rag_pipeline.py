"""Orchestration des etapes 6 a 8 : Retrieval -> Context Augmentation -> Generation."""
from src.config import (INSUFFICIENT_INFO_MESSAGE, INSUFFICIENT_INFO_MESSAGE_EN,
                        SIMILARITY_THRESHOLD, TOP_K)
from src.generator import generate_answer
from src.prompt import build_prompt, detect_language
from src.retriever import filter_relevant, retrieve


def list_sources(chunks: list[dict]) -> list[str]:
    """Liste des sources citees, sans doublon, sous la forme "Doc_Carthage.pdf, p. 2"."""
    sources = []
    for chunk in chunks:
        label = f"{chunk['source']}, p. {chunk['page']}"
        if label not in sources:
            sources.append(label)
    return sources


def is_insufficient(answer: str) -> bool:
    """Indique si la reponse du LLM est le message « information insuffisante »."""
    lower = answer.lower()
    return ("information suffisante" in lower or "pas d'information" in lower
            or "not find enough information" in lower)


def answer_question(question: str, top_k: int = TOP_K,
                    threshold: float = SIMILARITY_THRESHOLD) -> dict:
    """Retourne {"answer", "sources", "chunks", "insufficient", "language"} pour une question.

    1. Retrieval : Top-k chunks les plus proches (avec score de similarite).
    2. Filtrage : seuls les chunks au-dessus du seuil sont gardes. S'il n'en reste aucun,
       on renvoie directement le message « information insuffisante » (pas d'appel au LLM,
       donc pas d'hallucination possible).
    3. Context Augmentation : prompt = consignes + extraits sources + question.
    4. Generation : LLM via Groq (openai/gpt-oss-120b par defaut).
    """
    question = question.strip()
    language = detect_language(question)
    insufficient_message = (INSUFFICIENT_INFO_MESSAGE_EN if language == "en"
                            else INSUFFICIENT_INFO_MESSAGE)

    retrieved = retrieve(question, top_k=top_k)
    relevant = filter_relevant(retrieved, threshold=threshold)

    if not relevant:
        return {
            "answer": insufficient_message,
            "sources": [],
            "chunks": retrieved,
            "insufficient": True,
            "language": language,
        }

    messages = build_prompt(question, relevant)
    answer = generate_answer(messages)
    insufficient = is_insufficient(answer)
    return {
        "answer": answer,
        "sources": [] if insufficient else list_sources(relevant),
        "chunks": retrieved,
        "insufficient": insufficient,
        "language": language,
    }
