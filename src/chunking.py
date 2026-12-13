"""Etape 3 : Chunking & Metadata."""
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def get_text_splitter(chunk_size: int = CHUNK_SIZE,
                      chunk_overlap: int = CHUNK_OVERLAP) -> RecursiveCharacterTextSplitter:
    """Cree le decoupeur recursif : paragraphes, puis lignes, phrases, mots."""
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        length_function=len,
    )


def chunk_documents(pages: list[dict], chunk_size: int = CHUNK_SIZE,
                    chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Decoupe les pages en chunks avec metadonnees {source, page, chunk_id}.

    Chaque chunk garde le nom du fichier et le numero de page d'origine pour la citation.
    chunk_id est le numero du chunk dans son document (0, 1, 2, ...).
    """
    splitter = get_text_splitter(chunk_size, chunk_overlap)
    chunks = []
    counter_per_source: dict[str, int] = {}
    for page in pages:
        for piece in splitter.split_text(page["text"]):
            piece = piece.strip()
            if not piece:
                continue
            chunk_id = counter_per_source.get(page["source"], 0)
            counter_per_source[page["source"]] = chunk_id + 1
            chunks.append({
                "text": piece,
                "source": page["source"],
                "page": page["page"],
                "chunk_id": chunk_id,
            })
    return chunks
