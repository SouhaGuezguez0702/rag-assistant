"""Etape 8 : Answer Generation (LLM via l'API Groq)."""
from functools import lru_cache

from src.config import GROQ_API_KEY, LLM_MAX_TOKENS, LLM_MODEL, LLM_TEMPERATURE


@lru_cache(maxsize=1)
def get_groq_client():
    """Cree (une seule fois) le client Groq a partir de la cle GROQ_API_KEY du fichier .env."""
    from groq import Groq

    if not GROQ_API_KEY or GROQ_API_KEY == "votre_cle_ici":
        raise RuntimeError(
            "Cle Groq manquante : copiez .env.example en .env et mettez votre cle "
            "(https://console.groq.com/keys) dans GROQ_API_KEY."
        )
    return Groq(api_key=GROQ_API_KEY)


def generate_answer(messages: list[dict], model: str = LLM_MODEL,
                    temperature: float = LLM_TEMPERATURE,
                    max_tokens: int = LLM_MAX_TOKENS) -> str:
    """Appelle le LLM Groq avec les messages (system + user) et retourne la reponse textuelle.

    Temperature basse (0.1) : reponses factuelles et stables, fideles au contexte.
    """
    client = get_groq_client()
    extra = {}
    if "gpt-oss" in model:
        # modele a raisonnement : raisonnement court et non renvoye dans la reponse
        extra = {"reasoning_effort": "low", "include_reasoning": False}
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra or None,
    )
    return (completion.choices[0].message.content or "").strip()
