"""Etape 3 : Chunking & Metadata."""
from src.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_documents(pages: list[dict], chunk_size: int = CHUNK_SIZE,
                    chunk_overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Decoupe les pages en chunks avec metadonnees {source, page, chunk_id}.

    A implementer en phase 2 (RecursiveCharacterTextSplitter).
    """
    raise NotImplementedError("Phase 2")
