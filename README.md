# Smart Tourism Assistant – Tunisia

Guide touristique intelligent basé sur le RAG (Retrieval-Augmented Generation).

Mini-projet RAG (module Prompt Engineering & Agentic IA, 5ème année Génie Informatique DS, AU 2026/2027).

L'application répond aux questions des visiteurs sur les sites touristiques et culturels de la Tunisie
(Sidi Bou Saïd, Carthage, El Jem, Kairouan, etc. : histoire, patrimoine, que voir, conseils de visite)
**uniquement à partir d'un corpus de documents officiels** (fiches UNESCO, brochures de l'ONTT, Institut
national du patrimoine), et cite les sources (document et page) utilisées.

### Exemples de questions

- Que visiter à Sidi Bou Saïd ?
- Quelle est l'histoire de l'amphithéâtre d'El Jem ?
- Pourquoi Kairouan est-elle une ville sainte de l'islam ?
- What are the main archaeological remains of Carthage?

### Fonctionnalités supplémentaires

- **Recommandations** : proposer des sites selon les intérêts du visiteur (histoire, plages, architecture, religion…).
- **Comparaison** : comparer deux destinations (ex. « Carthage ou El Jem ? »).
- **Bilingue FR/EN** : l'assistant répond dans la langue de la question (français ou anglais).

## Pipeline RAG

| Étape | Fichier | Fonction |
|---|---|---|
| 1. Loading | `src/loader.py` | `load_documents()` |
| 2. Parsing & Preprocessing | `src/preprocessing.py` | `clean_text()`, `preprocess_documents()` |
| 3. Chunking & Metadata | `src/chunking.py` | `chunk_documents()` |
| 4. Embeddings | `src/embeddings.py` | `get_embedding_model()`, `embed_texts()` |
| 5. Indexing & Storage | `src/vector_store.py` | `build_index()`, `get_collection()` |
| 6. Retrieval | `src/retriever.py` | `retrieve()`, `filter_relevant()` |
| 7. Context Augmentation | `src/prompt.py` | `format_context()`, `build_prompt()` |
| 8. Answer Generation | `src/generator.py` | `generate_answer()` |
| Orchestration (6 → 8) | `src/rag_pipeline.py` | `answer_question()` |

## Stack

Streamlit (interface), PyMuPDF (parsing), LangChain Text Splitters (chunking),
Sentence Transformers `paraphrase-multilingual-MiniLM-L12-v2` (embeddings, dim. 384),
ChromaDB (vector store), Groq `openai/gpt-oss-120b` (LLM, modifiable via `GROQ_MODEL` dans `.env`).

## Installation

```bash
git clone https://github.com/<utilisateur>/rag-assistant.git
cd rag-assistant
python -m venv .venv
# Windows : .venv\Scripts\activate    |    Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Créer une clé API gratuite sur https://console.groq.com/keys, puis :

```bash
cp .env.example .env      # Windows : copy .env.example .env
# éditer .env et renseigner GROQ_API_KEY
```

## Lancement

```bash
python ingest.py                         # charge, découpe, vectorise et indexe le corpus
python ask.py "Que voir à Carthage ?"     # test rapide en ligne de commande
streamlit run app.py                     # lance l'interface
```

Si la similarité du meilleur chunk est inférieure au seuil (`SIMILARITY_THRESHOLD` dans
`src/config.py`), l'assistant répond « Je ne trouve pas d'information suffisante dans les documents »
sans appeler le LLM.

## Corpus

Les documents sont dans `data/corpus/`. Leurs URL et licences sont listées dans `data/SOURCES.md`.
