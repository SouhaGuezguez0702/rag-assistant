"""Interface Streamlit de l'assistant. Usage : py -m streamlit run app.py"""
import streamlit as st

from src.config import LLM_MODEL, SIMILARITY_THRESHOLD, TOP_K
from src.embeddings import get_embedding_model
from src.rag_pipeline import answer_question
from src.vector_store import get_collection

st.set_page_config(page_title="Smart Tourism Assistant – Tunisia", page_icon="🌴",
                   layout="wide")


@st.cache_resource(show_spinner="Chargement du modele d'embeddings...")
def load_model():
    """Charge le modele d'embeddings une seule fois pour toute la session Streamlit."""
    return get_embedding_model()


EXAMPLES = [
    "Que peut-on visiter a Carthage ?",
    "Quelle est l'histoire de l'amphitheatre d'El Jem ?",
    "Pourquoi Kairouan est-elle une ville sainte ?",
    "Compare Sidi Bou Said et Kairouan.",
    "I love Roman history, which site do you recommend?",
    "What is the Great Mosque of Kairouan?",
]

# ---------- Barre laterale : parametres ----------
with st.sidebar:
    st.header("Parametres")
    top_k = st.slider("Nombre de chunks (Top-k)", 1, 10, TOP_K)
    threshold = st.slider("Seuil de similarite", 0.0, 1.0, SIMILARITY_THRESHOLD, 0.05,
                          help="En dessous de ce score, un chunk est juge non pertinent.")
    show_chunks = st.checkbox("Afficher les chunks recuperes", value=True)
    st.divider()
    try:
        st.caption(f"Base vectorielle : {get_collection().count()} chunks indexes")
    except Exception:
        st.caption("Base vectorielle introuvable : lancez py ingest.py")
    st.caption(f"LLM : {LLM_MODEL} (Groq)")
    if st.button("Effacer la conversation"):
        st.session_state.messages = []
        st.rerun()

# ---------- En-tete ----------
st.title("🌴 Smart Tourism Assistant – Tunisia")
st.caption("Guide touristique RAG : Carthage, El Jem, Kairouan, Sidi Bou Said. "
           "Posez vos questions en francais ou en anglais.")

load_model()

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_details(result: dict) -> None:
    """Affiche les sources citees et, si demande, les chunks recuperes avec leur score."""
    if result.get("sources"):
        st.markdown("**Sources :** " + " · ".join(f"📄 {s}" for s in result["sources"]))
    if show_chunks and result.get("chunks"):
        with st.expander(f"Chunks recuperes ({len(result['chunks'])})"):
            for i, chunk in enumerate(result["chunks"], start=1):
                kept = "✅" if chunk["score"] >= result.get("threshold", threshold) else "❌"
                st.markdown(f"**{i}. {chunk['source']}, p. {chunk['page']}** "
                            f"— similarite {chunk['score']:.2f} {kept}")
                st.text(chunk["text"])


# ---------- Historique ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_details(message.get("result", {}))

# ---------- Exemples de questions ----------
example = None
if not st.session_state.messages:
    st.markdown("**Exemples de questions :**")
    cols = st.columns(3)
    for i, text in enumerate(EXAMPLES):
        if cols[i % 3].button(text, key=f"example_{i}", use_container_width=True):
            example = text

question = st.chat_input("Votre question / Your question...") or example

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Recherche dans les documents..."):
            try:
                result = answer_question(question, top_k=top_k, threshold=threshold)
                result["threshold"] = threshold
                answer = result["answer"]
            except Exception as error:
                result = {}
                answer = f"⚠️ Erreur : {error}"
        st.markdown(answer)
        show_details(result)

    st.session_state.messages.append({"role": "assistant", "content": answer,
                                      "result": result})
