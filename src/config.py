"""Parametres centralises du pipeline RAG."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Chemins
ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "data" / "corpus"
VECTOR_DB_DIR = ROOT_DIR / "vector_db"
COLLECTION_NAME = "tourisme_tunisie"

# Chunking (unite : caracteres)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Embeddings (modele multilingue FR/EN, dimension 384)
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Retrieval
TOP_K = 4
# Similarite cosinus minimale pour considerer qu'un chunk est pertinent
SIMILARITY_THRESHOLD = 0.30

# LLM (Groq)
# llama-3.3-70b-versatile a ete retire par Groq le 16/08/2026 ; remplacant recommande :
# openai/gpt-oss-120b. Modifiable sans toucher au code via GROQ_MODEL dans le fichier .env.
LLM_MODEL = os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b"
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 2048
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Message renvoye quand le corpus ne permet pas de repondre
INSUFFICIENT_INFO_MESSAGE = (
    "Je ne trouve pas d'information suffisante dans les documents pour repondre a cette question."
)
INSUFFICIENT_INFO_MESSAGE_EN = (
    "I could not find enough information in the documents to answer this question."
)
