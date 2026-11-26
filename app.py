"""
app.py – Streamlit front-end for the RAG Document Assistant.

Run locally:
    streamlit run app.py
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
import streamlit as st
from groq import Groq

# Load environment variables (.env in app dir or current working dir)
load_dotenv(Path(__file__).parent / ".env")
load_dotenv()

from rag import (
    RAGIndex,
    RetrievedChunk,
    build_index,
    build_prompt_messages,
    chunk_pages,
    extract_pdf_pages,
    retrieve,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📄",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session-state initialisation
# ---------------------------------------------------------------------------

if "chat_history" not in st.session_state:
    st.session_state.chat_history: list[dict] = []          # {"role", "content", "sources"}

if "rag_index" not in st.session_state:
    st.session_state.rag_index: RAGIndex | None = None

if "indexed_file_names" not in st.session_state:
    st.session_state.indexed_file_names: list[str] = []

# ---------------------------------------------------------------------------
# Groq client (key from env or Streamlit secrets)
# ---------------------------------------------------------------------------

def _get_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"].strip()
    except Exception:
        pass
    return ""


@st.cache_resource
def get_groq_client() -> Groq:
    api_key = _get_api_key()
    if not api_key:
        st.error(
            "⚠️ GROQ_API_KEY is not set. "
            "Add it to your `.env` file (locally) or Streamlit Cloud Secrets (deployed)."
        )
        st.stop()
    return Groq(api_key=api_key)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _file_names(files) -> list[str]:
    return [f.name for f in files] if files else []


def _process_uploads(uploaded_files) -> None:
    """Extract, chunk, embed, and index all uploaded PDFs."""
    all_chunks = []
    errors: list[str] = []

    progress = st.sidebar.progress(0, text="Processing PDFs…")
    total = len(uploaded_files)

    for i, uf in enumerate(uploaded_files):
        progress.progress((i) / total, text=f"Processing {uf.name}…")
        if not uf.name.lower().endswith(".pdf"):
            errors.append(f"❌ **{uf.name}**: Unsupported file type. Only PDF files are accepted.")
            continue
        try:
            pages = extract_pdf_pages(uf.read(), uf.name)
            chunks = chunk_pages(pages, uf.name)
            all_chunks.extend(chunks)
        except ValueError as exc:
            errors.append(f"❌ **{uf.name}**: {exc}")

    progress.progress(1.0, text="Building vector index…")

    if errors:
        for msg in errors:
            st.sidebar.error(msg, icon=None)

    if all_chunks:
        st.session_state.rag_index = build_index(all_chunks)
        st.session_state.indexed_file_names = _file_names(uploaded_files)
        progress.empty()
        st.sidebar.success(
            f"✅ Indexed **{len(all_chunks)}** chunks from "
            f"**{len(uploaded_files)}** file(s)."
        )
    else:
        st.session_state.rag_index = None
        st.session_state.indexed_file_names = []
        progress.empty()
        if not errors:
            st.sidebar.warning("No text could be extracted from the uploaded files.")


def _generate_answer(query: str, sources: list[RetrievedChunk]) -> str:
    """Call Groq and return the assistant's answer."""
    client = get_groq_client()
    messages = build_prompt_messages(query, sources)
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=messages,
            temperature=0.2,
            max_tokens=1024,
        )
        return (response.choices[0].message.content or "").strip()
    except Exception as exc:
        st.error(f"⚠️ Failed to generate answer from Groq ({model_name}): {exc}")
        return ""


# ---------------------------------------------------------------------------
# Sidebar – PDF upload
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("📄 RAG Document Assistant")
    st.markdown("Upload one or more PDFs, then ask questions about them.")
    st.divider()

    uploaded_files = st.file_uploader(
        "Upload PDF(s)",
        type="pdf",
        accept_multiple_files=True,
        help="Scanned, password-protected, or non-PDF files will show an error.",
    )

    # Only reindex when the set of uploaded files actually changes
    current_names = _file_names(uploaded_files)
    if uploaded_files and current_names != st.session_state.indexed_file_names:
        _process_uploads(uploaded_files)

    if not uploaded_files:
        st.session_state.rag_index = None
        st.session_state.indexed_file_names = []

    st.divider()
    if st.button("🗑️ Clear chat history"):
        st.session_state.chat_history = []
        st.rerun()

    st.caption("Powered by Groq · FAISS · `all-MiniLM-L6-v2`")

# ---------------------------------------------------------------------------
# Main area – Chat
# ---------------------------------------------------------------------------

st.header("Ask questions about your documents")

if not st.session_state.rag_index:
    st.info("👈 Upload at least one PDF in the sidebar to get started.")

# Render existing chat history
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📚 Sources", expanded=False):
                for rc in msg["sources"]:
                    st.markdown(
                        f"**{rc.chunk.source_file}** · Page {rc.chunk.page_number} "
                        f"· Chunk #{rc.chunk.chunk_index} "
                        f"· Score: `{rc.score:.3f}`"
                    )
                    st.caption(rc.chunk.text[:300] + ("…" if len(rc.chunk.text) > 300 else ""))
                    st.divider()

# Chat input
if prompt := st.chat_input("Ask a question about your documents…", disabled=not st.session_state.rag_index):
    # Show user message
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.chat_history.append({"role": "user", "content": prompt, "sources": []})

    # Retrieve and generate
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer…"):
            sources = retrieve(prompt, st.session_state.rag_index)
            answer = _generate_answer(prompt, sources)

        st.markdown(answer)

        if sources:
            with st.expander("📚 Sources", expanded=False):
                for rc in sources:
                    st.markdown(
                        f"**{rc.chunk.source_file}** · Page {rc.chunk.page_number} "
                        f"· Chunk #{rc.chunk.chunk_index} "
                        f"· Score: `{rc.score:.3f}`"
                    )
                    st.caption(rc.chunk.text[:300] + ("…" if len(rc.chunk.text) > 300 else ""))
                    st.divider()

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
        "sources": sources,
    })
