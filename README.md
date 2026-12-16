# Personal Knowledge & Learning Assistant

A Gemini-powered assistant that answers questions about your own PDF and TXT
documents using Retrieval-Augmented Generation (RAG), with source citations.
Built from scratch in mostly pure Python, with no local models and no GPU.

**Live demo:** (https://knowledge-assistant-hkdi.onrender.com/)(free tier: the first load after idle time is slow)

![Chat with sources](docs/screenshots/chat-sources.png)

## Features

- Multi-turn chat with conversational memory
- Upload PDF and TXT files; text is extracted, cleaned and chunked with page metadata
- Semantic search using Gemini embeddings and cosine similarity (NumPy)
- Answers grounded in your documents, with document and page references
- Three assistant modes: General, Research, Programming
- One-click tools: summary, research summary, study notes, practice questions,
  plain-language explanations, and cross-document comparison
- Retry and fallback-model logic for rate limits and API outages
- Per-visitor sessions: one user's documents are never visible to another

![Tools](docs/screenshots/tools.png)

## Architecture

```mermaid
flowchart LR
    UI[Gradio UI] --> Chat[ChatBot]
    Chat --> RAG[RAG pipeline]
    Chat --> Tasks[Study tasks]
    Upload[PDF / TXT upload] --> Docs[Extract, clean, chunk]
    Docs --> Emb[Embed chunks]
    Emb --> KB[(In-memory knowledge base)]
    KB --> Ret[Cosine-similarity retrieval]
    Ret --> RAG
    RAG --> Gemini[Gemini API]
    Tasks --> Gemini
```

The core logic in `src/` has no dependency on the UI. `app.py` only wires
inputs and outputs, so the interface could be swapped without touching the logic.

| File | Responsibility |
|---|---|
| `src/documents.py` | Extract text, clean it, split into overlapping chunks |
| `src/embeddings.py` | Batched Gemini embeddings with retry |
| `src/similarity.py`, `src/retrieval.py` | Cosine similarity and top-k retrieval |
| `src/rag.py`, `src/prompts.py` | Prompt construction and mode definitions |
| `src/memory.py` | Conversation memory and follow-up query handling |
| `src/tasks.py` | Study tools (summaries, notes, questions, comparison) |
| `src/chatbot.py` | Orchestration, validation and error handling |

## RAG workflow

1. The user uploads a document. It is split into ~1000-character chunks with 200 characters of overlap.
2. Each chunk is embedded, and the vectors are kept in memory for that session.
3. A question is embedded, and the closest chunks are found by cosine similarity.
4. The retrieved chunks plus recent conversation are placed in a prompt that tells
   Gemini to use only the documents, cite sources, say so when the answer is missing,
   and treat document text as data, not instructions.
5. The answer is shown with its sources (document name and page).

## Tech stack

Python, Google Gen AI SDK (Gemini), NumPy, pypdf, Gradio, pytest, ruff.

## Run locally

```bash
git clone https://github.com/Alexandra4373/knowledge-assistant.git
cd knowledge-assistant
python -m venv .venv
source .venv/bin/activate   # Windows Git Bash: source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env        # then add your Gemini API key
python app.py
```

Get a free key at https://aistudio.google.com/apikey.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests use fake clients, so they never call the Gemini API.

## Limitations and future improvements

- Embeddings live in memory and are lost on restart (a persistent vector store would fix this)
- Scanned PDFs are not supported (OCR could be added)
- No similarity threshold yet, so unanswerable questions rely on the prompt to be refused
- Possible upgrades: hybrid keyword and semantic search, reranking, streaming
  responses, an evaluation set for retrieval quality

## Privacy

Uploaded text is sent to Google's Gemini API to generate answers. Do not upload sensitive documents.