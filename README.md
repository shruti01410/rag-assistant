# RAG Document Assistant

A Streamlit web app that lets you upload PDF files and ask plain-English questions about them.
Answers are grounded entirely in the uploaded documents and each response cites the source file, page, and chunk.

## Live demo

> Deploy link goes here (Streamlit Cloud or Hugging Face Spaces)

---

## RAG flow

```
PDF files
   │
   ▼
[Extract text per page]   ← pypdf
   │
   ▼
[Recursive character chunking]  ← chunk_size=1000, overlap=200
   │
   ▼
[Embed chunks]  ← all-MiniLM-L6-v2  (sentence-transformers)
   │
   ▼
[In-memory index]  ← L2-normalised vectors, NumPy cosine similarity
   │
   ▼ (at query time)
[Embed question]
   │
   ▼
[Top-4 chunk retrieval]
   │
   ▼
[Build grounded prompt]
   │
   ▼
[Groq LLM – openai/gpt-oss-20b]
   │
   ▼
Answer + cited sources
```

---

## Design decisions

### Chunk size and overlap

| Parameter | Value | Reasoning |
|---|---|---|
| `chunk_size` | 1000 characters | Roughly 150–200 words – enough to hold one complete idea (a paragraph or argument) while staying well within the 256-token sequence limit of `all-MiniLM-L6-v2`. Smaller chunks lose context; larger chunks dilute relevance scores. |
| `chunk_overlap` | 200 characters | A 20% overlap means no sentence is cold-cut at a chunk boundary. Without it, a key sentence split between two chunks would be missed by retrieval. |
| Splitter | `RecursiveCharacterTextSplitter` | Tries to split on `\n\n` → `\n` → space, so it respects paragraph and sentence structure before resorting to mid-word cuts. |

### Embedding model

`sentence-transformers/all-MiniLM-L6-v2` was chosen because:
- **Free and local** – no API calls, no cost, no rate limits for embedding.
- **Fast on CPU** – 22 M parameters, produces 384-dim vectors in milliseconds.
- **Strong semantic quality** – top performer on MTEB for its size class.
- **Fits the chunk budget** – 256-token max input aligns with the 1000-char chunk target (English averages ~4 chars/token → 250 tokens/chunk).

### Vector store

Retrieval uses NumPy cosine similarity: chunk embeddings are L2-normalised once at index time, so a single matrix–vector dot product with the normalised query gives exact cosine scores, and `np.argsort` picks the top 4. This is exact search with no approximate-nearest-neighbour error, and at the document scale this task targets (thousands of chunks) it takes milliseconds.

An earlier version used FAISS (`IndexFlatIP`), which computes the same exact scores. It was replaced because `faiss-cpu` wheels were not available for the deployment Python version, and NumPy removes that native dependency without changing results.

### LLM

`openai/gpt-oss-20b` on Groq (configurable via `GROQ_MODEL`) provides:
- **Sub-second latency** thanks to Groq's LPU hardware.
- **Free tier** sufficient for demos.
- Instruction following good enough to respect the "answer only from context" prompt reliably.

---

## Project structure

```
rag-assistant/
├── .streamlit/
│   └── secrets.toml.example  # Template for Streamlit Cloud secrets
├── app.py              # Streamlit UI (upload, chat, source expanders)
├── rag.py              # RAG pipeline (extract, chunk, embed, index, retrieve, prompt)
├── requirements.txt    # Dependencies
├── runtime.txt         # Python version for Streamlit Cloud (3.12)
├── .env.example        # Template – copy to .env and add your key
├── .gitignore
└── README.md
```

---

## Local setup

**Prerequisites:** Python 3.10+ and a free [Groq API key](https://console.groq.com).

```bash
# 1. Clone the repo
git clone https://github.com/shruti01410/rag-assistant.git
cd rag-assistant

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your Groq key
cp .env.example .env
# edit .env and paste your GROQ_API_KEY

# 5. Run
streamlit run app.py
```

---

## Deployment (Streamlit Cloud)

1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Select your repo, branch `main`, and main file path `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   ```
5. Click **Deploy**. Never put the key in code or commit it.

---

## Edge-case handling

| Scenario | Behaviour |
|---|---|
| Password-protected PDF | Error: "is password-protected." |
| Scanned / image-only PDF | Error: "appears to be a scanned or image-only PDF with no extractable text." |
| Corrupt / non-PDF bytes | Error: "appears to be corrupted or is not a valid PDF." |
| Non-PDF file extension | Error: "Unsupported file type. Only PDF files are accepted." |
| Question not in documents | LLM replies: "I couldn't find this in the uploaded documents." |
| Empty index (no files yet) | Chat input is disabled until at least one file is indexed. |

---

## Known limitations

- **No OCR.** Scanned PDFs (image-based) cannot be processed. A future version could integrate `pytesseract` or `pdf2image`.
- **In-memory index.** The embedding index lives in Streamlit `session_state` and is lost on app restart or page refresh. Persistence would require writing the index to disk or a database.
- **Free-tier rate limits.** Groq's free tier has request-per-minute limits; large documents or rapid querying may hit them.
- **No multi-turn context.** Each question is answered independently. The LLM does not remember earlier turns in the conversation.
- **Single-language.** The embedding model works best with English text. Other languages will produce degraded retrieval quality.
