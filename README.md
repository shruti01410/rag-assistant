# RAG Document Assistant

Upload your PDFs and ask questions about them in plain English. The app answers **only from your documents** and shows exactly where each answer came from (file, page and chunk).

**Live app:** https://rag-assistant-q2uex34qv7paevxtzora8n.streamlit.app/

![RAG Document Assistant answering a question from an uploaded handbook, with sources](docs/screenshot.png)

## How it works

```
PDF  →  extract text per page  →  split into chunks  →  embed each chunk
                                                              │
Question  →  embed question  →  find the 4 closest chunks  ◄──┘
                                          │
                       send chunks + question to the LLM  →  answer + sources
```

1. **Read:** `pypdf` pulls the text out of every page.
2. **Chunk:** the text is split into ~1,000-character pieces that overlap by 200 characters.
3. **Embed:** each chunk becomes a vector using `all-MiniLM-L6-v2`, which runs locally for free.
4. **Search:** your question is embedded the same way, and the 4 most similar chunks are found with cosine similarity in NumPy.
5. **Answer:** those chunks go to a Groq LLM with one rule: answer only from this context. If the answer isn't there, it says so.

## Why these choices

| Choice | Why |
|---|---|
| **1,000-char chunks** | About one paragraph, enough to hold a full idea. It also fits the embedding model's 256-token limit (~4 characters per token). |
| **200-char overlap** | A sentence cut at a chunk boundary still appears whole in one of the two chunks. |
| **Recursive splitter** | Splits on paragraphs first, then lines, then spaces, so chunks follow the document's structure. |
| **`all-MiniLM-L6-v2`** | Free, fast on a CPU, no API key, and strong quality for its size. |
| **NumPy cosine search** | Exact results and plenty fast for a few thousand chunks. I started with FAISS, but its package wouldn't install on the cloud's Python version. NumPy gives the same results with one fewer native dependency. |
| **Groq (`openai/gpt-oss-20b`)** | Very fast responses, a free tier, and it follows the "only use the context" rule well. You can change the model with `GROQ_MODEL`. |

## Run it locally

You need Python 3.10+ and a free [Groq API key](https://console.groq.com/keys).

```bash
git clone https://github.com/shruti01410/rag-assistant.git
cd rag-assistant

python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env            # macOS/Linux: cp .env.example .env
# open .env and paste your GROQ_API_KEY

streamlit run app.py
```

**Deploying on Streamlit Cloud:** choose this repo with main file `app.py` and Python 3.12. Add `GROQ_API_KEY = "gsk_..."` under **Secrets**. Keys are never committed.

## What it handles

| If you… | The app… |
|---|---|
| upload a password-protected PDF | says it's password-protected |
| upload a scanned (image-only) PDF | says there's no text to read |
| upload a broken or non-PDF file | says the file isn't a valid PDF |
| ask something not in the documents | replies *"I couldn't find this in the uploaded documents."* |
| haven't uploaded anything yet | keeps the chat box disabled |

## Limitations

- **No OCR:** scanned PDFs can't be read.
- **Not saved:** the index lives in memory and is lost when the page refreshes.
- **No follow-up memory:** each question is answered on its own.
- **English works best,** because that's what the embedding model is trained for.
- **Free-tier limits:** Groq's free tier can rate-limit heavy use.

## Tech stack

Python · Streamlit · Groq API · sentence-transformers · LangChain Text Splitters · pypdf · NumPy

```
app.py            Streamlit UI (upload, chat, sources)
rag.py            The RAG pipeline (extract, chunk, embed, search, prompt)
requirements.txt  Pinned dependencies
.env.example      Template for your API key
```
