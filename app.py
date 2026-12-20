"""Interface Streamlit de l'assistant. Usage : py -m streamlit run app.py

Quatre espaces :
- Assistant : chat RAG avec sources citees et passages recuperes (score de similarite).
- Planifier : comparaison de deux sites et recommandation selon les centres d'interet.
- Explorer le corpus : recherche semantique seule (etape 6), sans appel au LLM.
- Fonctionnement : les 8 etapes du pipeline et les parametres utilises.
"""
import re
import time
from collections import Counter
from datetime import datetime

import pandas as pd
import streamlit as st

from src.config import (CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, LLM_MODEL,
                        LLM_TEMPERATURE, SIMILARITY_THRESHOLD, TOP_K)
from src.embeddings import get_embedding_model
from src.rag_pipeline import answer_question
from src.retriever import retrieve
from src.vector_store import get_collection

st.set_page_config(page_title="Smart Tourism Assistant – Tunisia", page_icon="🌴",
                   layout="wide", initial_sidebar_state="expanded")

# ======================================================================
# Donnees de l'interface
# ======================================================================
DESTINATIONS = {
    "Carthage": {"icon": "🏛️", "fr": "Cité punique et romaine", "en": "Punic and Roman city"},
    "El Jem": {"icon": "🏟️", "fr": "Amphithéâtre romain", "en": "Roman amphitheatre"},
    "Kairouan": {"icon": "🕌", "fr": "Ville sainte de l'islam", "en": "Holy city of Islam"},
    "Sidi Bou Saïd": {"icon": "🎨", "fr": "Village bleu et blanc", "en": "Blue and white village"},
}

INTERESTS = {
    "fr": ["Histoire romaine", "Civilisation punique", "Architecture islamique", "Spiritualité",
           "Art et peinture", "Vues sur la mer", "Balade et cafés", "Photographie"],
    "en": ["Roman history", "Punic civilisation", "Islamic architecture", "Spirituality",
           "Art and painting", "Sea views", "Strolls and cafés", "Photography"],
}

CRITERIA = {
    "fr": ["Histoire", "Époque", "Architecture", "Intérêt pour le visiteur", "Ambiance"],
    "en": ["History", "Period", "Architecture", "Interest for visitors", "Atmosphere"],
}

EXAMPLES = {
    "fr": [
        ("🏛️", "Que peut-on visiter à Carthage ?"),
        ("🏟️", "Quelle est l'histoire de l'amphithéâtre d'El Jem ?"),
        ("🕌", "Pourquoi Kairouan est-elle une ville sainte ?"),
        ("⚖️", "Compare Sidi Bou Saïd et Kairouan."),
        ("🧭", "J'aime l'histoire romaine, quel site me conseilles-tu ?"),
        ("🎨", "Pourquoi Sidi Bou Saïd attire-t-il les artistes ?"),
    ],
    "en": [
        ("🏛️", "What can I visit in Carthage?"),
        ("🏟️", "What is the history of the El Jem amphitheatre?"),
        ("🕌", "What is the Great Mosque of Kairouan?"),
        ("⚖️", "Compare Sidi Bou Said and Kairouan."),
        ("🧭", "I love Roman history, which site do you recommend?"),
        ("🎨", "Why is Sidi Bou Said popular with artists?"),
    ],
}

# Textes de l'interface en francais et en anglais
T = {
    "fr": {
        "subtitle": "Votre guide touristique intelligent, fondé uniquement sur des documents "
                    "officiels (UNESCO, Wikipédia). Posez vos questions en français ou en anglais.",
        "nav_chat": "💬 Assistant", "nav_plan": "🧭 Planifier", "nav_search": "🔎 Explorer le corpus",
        "nav_about": "⚙️ Fonctionnement",
        "destinations": "Destinations",
        "discover": "Cliquez sur un site pour le découvrir :",
        "ask_site": "Que peut-on visiter à {site} et quelle est son histoire ?",
        "settings": "Réglages de la recherche", "top_k": "Nombre de passages (Top-k)",
        "threshold": "Seuil de similarité",
        "threshold_help": "En dessous de ce score, un passage est jugé non pertinent et "
                          "n'est pas transmis au LLM.",
        "show_chunks": "Afficher les passages récupérés",
        "status": "État du système", "chunks_indexed": "passages indexés",
        "docs": "documents", "no_db": "Base vectorielle introuvable : lancez `py ingest.py`.",
        "clear": "🗑️ Nouvelle conversation", "download": "⬇️ Exporter la conversation",
        "welcome_title": "Bienvenue ! Par où commencer ?",
        "welcome": "Choisissez une question ci-dessous, une destination dans le menu de gauche, "
                   "ou écrivez votre propre question.",
        "input": "Posez votre question sur Carthage, El Jem, Kairouan ou Sidi Bou Saïd...",
        "thinking": "Recherche dans les documents puis rédaction de la réponse...",
        "error": "Une erreur est survenue",
        "sources": "Sources", "passages": "Passages récupérés",
        "kept": "retenu", "rejected": "sous le seuil", "page": "p.",
        "similarity": "similarité",
        "meta": "⏱️ {t:.1f} s · 🌐 réponse en {lang} · 📚 {n} passage(s) retenu(s) sur {k}",
        "lang_fr": "français", "lang_en": "anglais",
        "insufficient": "Le corpus ne contient pas cette information : l'assistant préfère "
                        "ne pas inventer de réponse.",
        "compare_title": "⚖️ Comparer deux destinations",
        "compare_help": "Choisissez deux sites et les critères qui vous intéressent.",
        "site_a": "Premier site", "site_b": "Second site", "criteria": "Critères",
        "compare_btn": "Comparer",
        "compare_q": "Compare {a} et {b}{crit}. Présente les points communs et les différences.",
        "compare_crit": " selon ces critères : {c}",
        "same_site": "Choisissez deux sites différents.",
        "reco_title": "🧭 Recevoir une recommandation",
        "reco_help": "Dites-nous ce que vous aimez, l'assistant vous propose les sites adaptés.",
        "interests": "Vos centres d'intérêt", "extra": "Précisions (facultatif)",
        "extra_ph": "Ex. : je voyage en famille, je n'ai qu'une journée...",
        "reco_btn": "Me recommander des sites",
        "reco_q": "J'aime : {i}.{x} Quel(s) site(s) me recommandes-tu et pourquoi ?",
        "need_interest": "Choisissez au moins un centre d'intérêt.",
        "plan_note": "La question est envoyée à l'Assistant : la réponse s'affiche dans la conversation.",
        "search_title": "🔎 Explorer le corpus",
        "search_help": "Recherche sémantique seule (étape 6 : Retrieval), sans appel au LLM. "
                       "Utile pour vérifier quels passages seraient transmis au modèle.",
        "search_input": "Texte à rechercher", "search_ph": "Ex. : amphithéâtre romain",
        "search_btn": "Rechercher",
        "results": "{n} passage(s) trouvé(s), {k} au-dessus du seuil de {s:.2f}",
        "about_title": "⚙️ Comment fonctionne l'assistant ?",
        "about_intro": "L'assistant suit une architecture RAG (Retrieval-Augmented Generation) : "
                       "il cherche d'abord les passages pertinents dans le corpus, puis demande au "
                       "LLM de répondre uniquement à partir de ces passages, en citant ses sources.",
        "step": "Étape", "file": "Fichier", "function": "Fonction", "role": "Rôle",
        "params": "Paramètres utilisés", "corpus": "Composition du corpus",
        "you": "Vous", "assistant": "Assistant",
    },
    "en": {
        "subtitle": "Your smart travel guide, grounded only in official documents "
                    "(UNESCO, Wikipedia). Ask your questions in French or English.",
        "nav_chat": "💬 Assistant", "nav_plan": "🧭 Plan", "nav_search": "🔎 Explore the corpus",
        "nav_about": "⚙️ How it works",
        "destinations": "Destinations",
        "discover": "Click a site to discover it:",
        "ask_site": "What can I visit in {site} and what is its history?",
        "settings": "Search settings", "top_k": "Number of passages (Top-k)",
        "threshold": "Similarity threshold",
        "threshold_help": "Below this score, a passage is considered irrelevant and is not "
                          "sent to the LLM.",
        "show_chunks": "Show retrieved passages",
        "status": "System status", "chunks_indexed": "indexed passages",
        "docs": "documents", "no_db": "Vector store not found: run `py ingest.py`.",
        "clear": "🗑️ New conversation", "download": "⬇️ Export conversation",
        "welcome_title": "Welcome! Where to start?",
        "welcome": "Pick a question below, a destination in the left menu, or type your own question.",
        "input": "Ask about Carthage, El Jem, Kairouan or Sidi Bou Said...",
        "thinking": "Searching the documents and writing the answer...",
        "error": "An error occurred",
        "sources": "Sources", "passages": "Retrieved passages",
        "kept": "kept", "rejected": "below threshold", "page": "p.",
        "similarity": "similarity",
        "meta": "⏱️ {t:.1f} s · 🌐 answer in {lang} · 📚 {n} passage(s) kept out of {k}",
        "lang_fr": "French", "lang_en": "English",
        "insufficient": "The corpus does not contain this information: the assistant prefers "
                        "not to make up an answer.",
        "compare_title": "⚖️ Compare two destinations",
        "compare_help": "Pick two sites and the criteria you care about.",
        "site_a": "First site", "site_b": "Second site", "criteria": "Criteria",
        "compare_btn": "Compare",
        "compare_q": "Compare {a} and {b}{crit}. Present the similarities and differences.",
        "compare_crit": " on these criteria: {c}",
        "same_site": "Pick two different sites.",
        "reco_title": "🧭 Get a recommendation",
        "reco_help": "Tell us what you like, the assistant suggests the right sites.",
        "interests": "Your interests", "extra": "Details (optional)",
        "extra_ph": "E.g. I travel with my family, I only have one day...",
        "reco_btn": "Recommend sites",
        "reco_q": "I like: {i}.{x} Which site(s) do you recommend and why?",
        "need_interest": "Pick at least one interest.",
        "plan_note": "The question is sent to the Assistant: the answer appears in the conversation.",
        "search_title": "🔎 Explore the corpus",
        "search_help": "Semantic search only (step 6: Retrieval), without calling the LLM. "
                       "Useful to check which passages would be sent to the model.",
        "search_input": "Text to search", "search_ph": "E.g. Roman amphitheatre",
        "search_btn": "Search",
        "results": "{n} passage(s) found, {k} above the {s:.2f} threshold",
        "about_title": "⚙️ How does the assistant work?",
        "about_intro": "The assistant follows a RAG (Retrieval-Augmented Generation) architecture: "
                       "it first looks for relevant passages in the corpus, then asks the LLM to "
                       "answer only from these passages, citing its sources.",
        "step": "Step", "file": "File", "function": "Function", "role": "Role",
        "params": "Parameters", "corpus": "Corpus content",
        "you": "You", "assistant": "Assistant",
    },
}

PIPELINE = [
    ("1. Loading", "src/loader.py", "load_documents()", "Lecture des PDF, page par page"),
    ("2. Preprocessing", "src/preprocessing.py", "preprocess_documents()",
     "Nettoyage du texte (en-têtes, menus, espaces)"),
    ("3. Chunking", "src/chunking.py", "chunk_documents()",
     f"Découpage en passages de {CHUNK_SIZE} caractères (chevauchement {CHUNK_OVERLAP})"),
    ("4. Embeddings", "src/embeddings.py", "embed_texts()", "Vecteurs multilingues de dimension 384"),
    ("5. Indexing", "src/vector_store.py", "build_index()", "Stockage dans ChromaDB (distance cosinus)"),
    ("6. Retrieval", "src/retriever.py", "retrieve(), filter_relevant()",
     "Top-k passages les plus proches + seuil de similarité"),
    ("7. Augmentation", "src/prompt.py", "build_prompt()", "Consignes + contexte sourcé + question"),
    ("8. Generation", "src/generator.py", "generate_answer()", f"LLM {LLM_MODEL} via Groq"),
]

# ======================================================================
# Style
# ======================================================================
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1100px;}
.hero {
    background: linear-gradient(120deg, #0B4F8A 0%, #1679C9 60%, #3FA2E8 100%);
    border-radius: 18px; padding: 1.6rem 2rem; color: #fff; margin-bottom: 1.2rem;
    box-shadow: 0 6px 20px rgba(11, 79, 138, .18); position: relative; overflow: hidden;
}
.hero:after {
    content: ""; position: absolute; right: -40px; top: -40px; width: 220px; height: 220px;
    border-radius: 50%; background: rgba(255,255,255,.08);
}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 .3rem 0; padding: 0;}
.hero p {color: #E6F1FB; margin: 0 0 .8rem 0; font-size: 1rem; max-width: 760px;}
.hero .chip {
    display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.3);
    border-radius: 999px; padding: .15rem .7rem; margin: 0 .35rem .3rem 0; font-size: .85rem;
}
.welcome {
    background: #F1F6FB; border: 1px dashed #B9D3EC; border-radius: 14px;
    padding: 1rem 1.2rem; margin-bottom: .8rem;
}
.welcome h3 {margin: 0 0 .2rem 0; color: #0B4F8A; font-size: 1.15rem;}
.welcome p {margin: 0; color: #46586A;}
.meta {color: #6B7B8C; font-size: .8rem; margin-top: .2rem;}
.src-chip {
    display: inline-block; background: #E8F1FB; color: #0B4F8A; border: 1px solid #C9DDF2;
    border-radius: 999px; padding: .1rem .65rem; margin: .15rem .3rem .15rem 0; font-size: .82rem;
}
.stat {font-size: 1.6rem; font-weight: 700; color: #0B4F8A; line-height: 1.1;}
.stat-label {color: #5B6B7B; font-size: .8rem;}
</style>
""", unsafe_allow_html=True)

# ======================================================================
# Etat de session et fonctions utilitaires
# ======================================================================
st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)
st.session_state.setdefault("mode", "chat")
st.session_state.setdefault("ui_lang", "fr")


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings...")
def load_model():
    """Charge le modele d'embeddings une seule fois pour toute la session Streamlit."""
    return get_embedding_model()


@st.cache_data(ttl=60, show_spinner=False)
def corpus_stats() -> dict:
    """Nombre de passages indexes par document (lu dans ChromaDB)."""
    data = get_collection().get(include=["metadatas"])
    return dict(sorted(Counter(m["source"] for m in data["metadatas"]).items()))


def ask(question: str) -> None:
    """Callback : envoie une question a l'Assistant (depuis un bouton ou un formulaire)."""
    st.session_state.pending = question
    st.session_state.mode = "chat"


def clear_conversation() -> None:
    st.session_state.messages = []
    st.session_state.pending = None


_CITATION = re.compile(r"[\[【]([^\[\]【】\n]*?\.(?:pdf|txt|md)\b[^\[\]【】\n]*)[\]】]", re.I)


def format_answer(answer: str) -> str:
    """Met en valeur les citations [Doc.pdf, p. X] sous forme de badges."""
    return _CITATION.sub(lambda m: f":blue-background[📄 {m.group(1).strip()}]", answer)


def conversation_markdown(lang: str) -> str:
    """Conversation complete au format Markdown (export)."""
    lines = [f"# Smart Tourism Assistant – Tunisia\n\n_{datetime.now():%d/%m/%Y %H:%M}_\n"]
    for message in st.session_state.messages:
        who = T[lang]["you"] if message["role"] == "user" else T[lang]["assistant"]
        lines.append(f"**{who} :**\n\n{message['content']}\n")
        sources = message.get("result", {}).get("sources")
        if sources:
            lines.append(f"_{T[lang]['sources']} : {' ; '.join(sources)}_\n")
    return "\n".join(lines)


def show_chunk(i: int, chunk: dict, threshold: float, t: dict) -> None:
    """Affiche un passage recupere : source, page, score de similarite et texte."""
    kept = chunk["score"] >= threshold
    with st.container(border=True):
        left, right = st.columns([3, 2])
        left.markdown(f"**#{i} · {chunk['source']}** · {t['page']} {chunk['page']}  \n"
                      + (f":green[✅ {t['kept']}]" if kept else f":red[⛔ {t['rejected']}]"))
        right.progress(min(max(chunk["score"], 0.0), 1.0),
                       text=f"{t['similarity']} {chunk['score']:.2f}")
        st.caption(chunk["text"])


def show_details(result: dict, t: dict, show_chunks: bool) -> None:
    """Sous une reponse : sources citees, informations de traitement et passages recuperes."""
    if not result:
        return
    if result.get("insufficient"):
        st.info(t["insufficient"], icon="ℹ️")
    if result.get("sources"):
        chips = "".join(f'<span class="src-chip">📄 {s}</span>' for s in result["sources"])
        st.markdown(f"**{t['sources']} :** {chips}", unsafe_allow_html=True)
    chunks = result.get("chunks", [])
    threshold = result.get("threshold", SIMILARITY_THRESHOLD)
    if "elapsed" in result:
        kept = sum(c["score"] >= threshold for c in chunks)
        lang = t["lang_en"] if result.get("language") == "en" else t["lang_fr"]
        st.markdown(f'<div class="meta">{t["meta"].format(t=result["elapsed"], lang=lang, n=kept, k=len(chunks))}</div>',
                    unsafe_allow_html=True)
    if show_chunks and chunks:
        with st.expander(f"🔍 {t['passages']} ({len(chunks)})"):
            for i, chunk in enumerate(chunks, start=1):
                show_chunk(i, chunk, threshold, t)


# ======================================================================
# Barre laterale
# ======================================================================
with st.sidebar:
    lang_choice = st.radio("Langue / Language", ["🇫🇷 Français", "🇬🇧 English"], horizontal=True,
                           index=0 if st.session_state.ui_lang == "fr" else 1)
    st.session_state.ui_lang = "en" if "English" in lang_choice else "fr"
    lang = st.session_state.ui_lang
    t = T[lang]

    st.subheader(f"🗺️ {t['destinations']}")
    st.caption(t["discover"])
    for name, info in DESTINATIONS.items():
        st.button(f"{info['icon']} **{name}** · {info[lang]}", key=f"dest_{name}",
                  use_container_width=True, on_click=ask,
                  args=(t["ask_site"].format(site=name),))

    with st.expander(f"🎛️ {t['settings']}"):
        top_k = st.slider(t["top_k"], 1, 10, TOP_K)
        threshold = st.slider(t["threshold"], 0.0, 1.0, SIMILARITY_THRESHOLD, 0.05,
                              help=t["threshold_help"])
        show_chunks = st.toggle(t["show_chunks"], value=True)

    st.subheader(f"📊 {t['status']}")
    try:
        stats = corpus_stats()
        c1, c2 = st.columns(2)
        c1.markdown(f'<div class="stat">{sum(stats.values())}</div>'
                    f'<div class="stat-label">{t["chunks_indexed"]}</div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="stat">{len(stats)}</div>'
                    f'<div class="stat-label">{t["docs"]}</div>', unsafe_allow_html=True)
        if not stats:
            st.warning(t["no_db"])
    except Exception:
        stats = {}
        st.warning(t["no_db"])
    st.caption(f"🤖 LLM : `{LLM_MODEL}` (Groq)  \n🧬 Embeddings : `{EMBEDDING_MODEL.split('/')[-1]}`")

    st.divider()
    st.button(t["clear"], on_click=clear_conversation, use_container_width=True,
              disabled=not st.session_state.messages)
    st.download_button(t["download"], conversation_markdown(lang), use_container_width=True,
                       file_name="conversation_smart_tourism.md", mime="text/markdown",
                       disabled=not st.session_state.messages)

# ======================================================================
# En-tete et navigation
# ======================================================================
chips = "".join(f'<span class="chip">{d["icon"]} {n}</span>' for n, d in DESTINATIONS.items())
st.markdown(f'<div class="hero"><h1>🌴 Smart Tourism Assistant – Tunisia</h1>'
            f'<p>{t["subtitle"]}</p>{chips}</div>', unsafe_allow_html=True)

MODES = {"chat": t["nav_chat"], "plan": t["nav_plan"], "search": t["nav_search"],
         "about": t["nav_about"]}
if hasattr(st, "segmented_control"):
    st.segmented_control("Navigation", list(MODES), format_func=MODES.get, key="mode",
                         label_visibility="collapsed")
else:  # anciennes versions de Streamlit
    st.radio("Navigation", list(MODES), format_func=MODES.get, key="mode", horizontal=True,
             label_visibility="collapsed")
mode = st.session_state.mode or "chat"

try:
    load_model()
except Exception as error:
    st.error(f"{t['error']} : {error}")
    st.stop()

# ======================================================================
# Page : Assistant (chat)
# ======================================================================
if mode == "chat":
    for message in st.session_state.messages:
        avatar = "🧳" if message["role"] == "user" else "🌴"
        with st.chat_message(message["role"], avatar=avatar):
            if message["role"] == "assistant":
                st.markdown(format_answer(message["content"]))
                show_details(message.get("result", {}), t, show_chunks)
            else:
                st.markdown(message["content"])

    if not st.session_state.messages and not st.session_state.pending:
        st.markdown(f'<div class="welcome"><h3>👋 {t["welcome_title"]}</h3>'
                    f'<p>{t["welcome"]}</p></div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (icon, text) in enumerate(EXAMPLES[lang]):
            cols[i % 3].button(f"{icon} {text}", key=f"example_{i}", use_container_width=True,
                               on_click=ask, args=(text,))

    question = st.chat_input(t["input"])
    if not question and st.session_state.pending:
        question = st.session_state.pending
    st.session_state.pending = None

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧳"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🌴"):
            start = time.perf_counter()
            with st.spinner(t["thinking"]):
                try:
                    result = answer_question(question, top_k=top_k, threshold=threshold)
                    result["threshold"] = threshold
                    result["elapsed"] = time.perf_counter() - start
                    answer = result["answer"]
                except Exception as error:
                    result = {}
                    answer = f"⚠️ {t['error']} : {error}"
            st.markdown(format_answer(answer))
            show_details(result, t, show_chunks)

        st.session_state.messages.append({"role": "assistant", "content": answer,
                                          "result": result})
        st.rerun()  # met a jour la barre laterale (export, nouvelle conversation)

# ======================================================================
# Page : Planifier (comparaison + recommandation)
# ======================================================================
elif mode == "plan":
    names = list(DESTINATIONS)
    col_compare, col_reco = st.columns(2, gap="large")

    with col_compare, st.container(border=True):
        st.subheader(t["compare_title"])
        st.caption(t["compare_help"])
        a, b = st.columns(2)
        site_a = a.selectbox(t["site_a"], names, index=0)
        site_b = b.selectbox(t["site_b"], names, index=2)
        criteria = st.multiselect(t["criteria"], CRITERIA[lang], default=CRITERIA[lang][:3])
        crit = t["compare_crit"].format(c=", ".join(c.lower() for c in criteria)) if criteria else ""
        if site_a == site_b:
            st.warning(t["same_site"])
        st.button(t["compare_btn"], type="primary", use_container_width=True,
                  disabled=site_a == site_b, on_click=ask,
                  args=(t["compare_q"].format(a=site_a, b=site_b, crit=crit),))

    with col_reco, st.container(border=True):
        st.subheader(t["reco_title"])
        st.caption(t["reco_help"])
        interests = st.multiselect(t["interests"], INTERESTS[lang],
                                   default=INTERESTS[lang][:1])
        extra = st.text_input(t["extra"], placeholder=t["extra_ph"])
        x = f" {extra.strip().rstrip('.')}." if extra.strip() else ""
        st.button(t["reco_btn"], type="primary", use_container_width=True,
                  disabled=not interests, on_click=ask,
                  args=(t["reco_q"].format(i=", ".join(i.lower() for i in interests), x=x),))
        if not interests:
            st.warning(t["need_interest"])

    st.caption(f"💡 {t['plan_note']}")

# ======================================================================
# Page : Explorer le corpus (Retrieval seul)
# ======================================================================
elif mode == "search":
    st.subheader(t["search_title"])
    st.caption(t["search_help"])
    with st.form("search_form", border=False):
        col_q, col_btn = st.columns([5, 1], vertical_alignment="bottom")
        query = col_q.text_input(t["search_input"], placeholder=t["search_ph"])
        submitted = col_btn.form_submit_button(t["search_btn"], type="primary",
                                               use_container_width=True)
    if submitted and query.strip():
        try:
            chunks = retrieve(query.strip(), top_k=top_k)
        except Exception as error:
            st.error(f"{t['error']} : {error}")
            chunks = []
        if chunks:
            kept = sum(c["score"] >= threshold for c in chunks)
            st.markdown(t["results"].format(n=len(chunks), k=kept, s=threshold))
            for i, chunk in enumerate(chunks, start=1):
                show_chunk(i, chunk, threshold, t)

# ======================================================================
# Page : Fonctionnement
# ======================================================================
else:
    st.subheader(t["about_title"])
    st.write(t["about_intro"])
    st.dataframe(
        [{t["step"]: s, t["file"]: f, t["function"]: fn, t["role"]: r} for s, f, fn, r in PIPELINE],
        hide_index=True, use_container_width=True,
    )
    col_params, col_corpus = st.columns(2, gap="large")
    with col_params:
        st.markdown(f"**{t['params']}**")
        st.markdown(
            f"- Chunking : {CHUNK_SIZE} caractères, chevauchement {CHUNK_OVERLAP}\n"
            f"- Embeddings : `{EMBEDDING_MODEL}`\n"
            f"- Top-k : {top_k} · seuil : {threshold:.2f}\n"
            f"- LLM : `{LLM_MODEL}` · température {LLM_TEMPERATURE}"
        )
    with col_corpus:
        st.markdown(f"**{t['corpus']}**")
        if stats:
            st.bar_chart(pd.DataFrame({"chunks": stats}), horizontal=True, color="#1679C9",
                         height=200)
        else:
            st.warning(t["no_db"])
