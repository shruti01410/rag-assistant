"""
rag.py – Core RAG pipeline: PDF extraction, chunking, embedding, indexing, and retrieval.

Uses NumPy-based cosine similarity instead of FAISS so the app runs on
any Python version (including 3.14) without binary wheels.
"""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pypdf
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CHUNK_SIZE = 1000      # ~1 000 characters comfortably holds one complete idea
CHUNK_OVERLAP = 200    # 200-char overlap prevents sentences being cut at boundaries
TOP_K = 4              # number of chunks to retrieve per query
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    text: str
    source_file: str
    page_number: int
    chunk_index: int


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class RAGIndex:
    """Holds L2-normalised embeddings (NumPy array) and chunk metadata."""
    embeddings: np.ndarray          # shape (n_chunks, embedding_dim), float32, L2-normalised
    chunks: list[Chunk] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Singleton embedding model
# ---------------------------------------------------------------------------

_model: Optional[SentenceTransformer] = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


# ---------------------------------------------------------------------------
# PDF extraction
# ---------------------------------------------------------------------------

def extract_pdf_pages(file_bytes: bytes, filename: str) -> list[tuple[str, int]]:
    """
    Extract (text, page_number) tuples from a PDF byte stream.

    Raises:
        ValueError: for password-protected PDFs, scanned/empty PDFs, or corrupt files.
    """
    try:
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
    except pypdf.errors.PdfReadError as exc:
        raise ValueError(
            f"'{filename}' appears to be corrupted or is not a valid PDF. ({exc})"
        ) from exc

    if reader.is_encrypted:
        raise ValueError(
            f"'{filename}' is password-protected. Please provide an unlocked version."
        )

    pages: list[tuple[str, int]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((text, page_num))

    total_text = "".join(t for t, _ in pages).strip()
    if not total_text:
        raise ValueError(
            f"'{filename}' appears to be a scanned or image-only PDF with no extractable text. "
            "OCR is not supported in this version."
        )

    return pages


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def chunk_pages(pages: list[tuple[str, int]], source_file: str) -> list[Chunk]:
    """Split each page's text into overlapping chunks tagged with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""],
    )

    chunks: list[Chunk] = []
    global_idx = 0
    for text, page_num in pages:
        if not text.strip():
            continue
        for raw in splitter.split_text(text):
            if raw.strip():
                chunks.append(Chunk(
                    text=raw.strip(),
                    source_file=source_file,
                    page_number=page_num,
                    chunk_index=global_idx,
                ))
                global_idx += 1

    return chunks


# ---------------------------------------------------------------------------
# Embedding and index construction (NumPy, no FAISS)
# ---------------------------------------------------------------------------

def _l2_normalise(vecs: np.ndarray) -> np.ndarray:
    """Return L2-normalised copy of a 2-D array (row-wise)."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (vecs / norms).astype("float32")


def build_index(all_chunks: list[Chunk]) -> RAGIndex:
    """
    Embed all chunks and store L2-normalised vectors.
    Cosine similarity is then just a dot product between normalised vectors.
    """
    model = get_model()
    texts = [c.text for c in all_chunks]
    embeddings = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
    embeddings = _l2_normalise(embeddings)
    return RAGIndex(embeddings=embeddings, chunks=all_chunks)


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def retrieve(query: str, rag_index: RAGIndex, top_k: int = TOP_K) -> list[RetrievedChunk]:
    """
    Embed the query, compute cosine similarity with all stored chunks via NumPy
    dot product (vectors are L2-normalised), and return top-k results.
    """
    if rag_index.embeddings is None or len(rag_index.chunks) == 0:
        return []

    model = get_model()
    q_emb = model.encode([query], show_progress_bar=False, convert_to_numpy=True)
    q_emb = _l2_normalise(q_emb)[0]   # shape (dim,)

    # cosine similarity = dot product of normalised vectors
    scores = rag_index.embeddings @ q_emb   # shape (n_chunks,)

    k = min(top_k, len(rag_index.chunks))
    top_indices = np.argsort(scores)[::-1][:k]

    return [
        RetrievedChunk(chunk=rag_index.chunks[i], score=float(scores[i]))
        for i in top_indices
    ]


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions strictly based on "
    "the document context provided below. "
    "If the answer cannot be found in the context, reply with exactly: "
    "'I couldn\\'t find this in the uploaded documents.'\n"
    "Do not make up information or use outside knowledge.\n"
)


def build_prompt_messages(query: str, chunks: list[RetrievedChunk]) -> list[dict]:
    """Build the message list for the Groq chat completion call."""
    if not chunks:
        context = "(No relevant context found.)"
    else:
        context_parts = []
        for i, rc in enumerate(chunks, start=1):
            snippet = rc.chunk.text[:600]
            context_parts.append(
                f"[{i}] Source: {rc.chunk.source_file}, Page {rc.chunk.page_number}\n{snippet}"
            )
        context = "\n\n---\n\n".join(context_parts)

    user_content = f"Context:\n{context}\n\nQuestion: {query}"

    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
