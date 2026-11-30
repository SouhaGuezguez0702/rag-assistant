# Assistant de recherche RAG : IA et imagerie médicale

Mini-projet RAG (module Prompt Engineering & Agentic IA, 5ème année Génie Informatique DS, AU 2026/2027).

L'application répond à des questions sur l'intelligence artificielle appliquée à l'imagerie médicale
(détection, segmentation, classification d'images radiologiques, limites et enjeux) **uniquement à partir
d'un corpus d'articles en accès libre**, et cite les sources (document et page) utilisées.

## Pipeline RAG

| Étape | Fichier | Fonction |
|---|---|---|
| 1. Loading | `src/loader.py` | `load_documents()` |
| 2. Parsing & Preprocessing | `src/preprocessing.py` | `clean_text()`, `preprocess_documents()` |
| 3. Chunking & Metadata | `src/chunking.py` | `chunk_documents()` |
| 4. Embeddings | `src/embeddings.py` | `get_embedding_model()`, `embed_texts()` |
| 5. Indexing & Storage | `src/vector_store.py` | `build_index()`, `get_collection()` |
| 6. Retrieval | `src/retriever.py` | `retrieve()` |
| 7. Context Augmentation | `src/prompt.py` | `build_prompt()` |
| 8. Answer Generation | `src/generator.py` | `generate_answer()` |

## Stack

Streamlit (interface), PyMuPDF (parsing), LangChain Text Splitters (chunking),
Sentence Transformers `paraphrase-multilingual-MiniLM-L12-v2` (embeddings, dim. 384),
ChromaDB (vector store), Groq `llama-3.3-70b-versatile` (LLM).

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
python ingest.py          # charge, découpe, vectorise et indexe le corpus
streamlit run app.py      # lance l'interface
```

## Corpus

Les documents sont dans `data/corpus/`. Leurs URL et licences sont listées dans `data/SOURCES.md`.
