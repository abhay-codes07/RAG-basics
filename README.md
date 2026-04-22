# SmartRAG - Personal Knowledge Assistant

A powerful RAG (Retrieval-Augmented Generation) chatbot that turns your documents into an intelligent, searchable knowledge base. Upload PDFs, Word docs, text files, CSVs, or web pages — then ask questions, get summaries, extract tasks, and more.

## Features

- **Multi-format ingestion**: PDF, DOCX, TXT, Markdown, CSV, JSON, and web URLs
- **Hybrid search**: Combines vector similarity (ChromaDB + sentence-transformers) with BM25 keyword matching for superior retrieval
- **Multi-query retrieval**: Automatically expands your query into variations for better recall
- **5 assistant modes**:
  - **Q&A** — Answer questions with cited sources
  - **Summarize** — Comprehensive document summaries
  - **Extract Tasks** — Pull out action items, to-dos, and deadlines
  - **Compare** — Side-by-side document comparison
  - **Explain** — Break down complex topics simply
- **Multi-LLM support**: Groq (free, ultra-fast cloud API) or Ollama (free local models) — 100% free
- **Web search fallback**: Automatically searches the web when your KB doesn't have the answer
- **Conversation memory**: Supports follow-up questions with context
- **Source citations**: Every answer links back to the exact document chunks used
- **Persistent storage**: Your knowledge base persists across sessions

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your LLM provider

Copy the example env file and add your API key(s):

```bash
cp .env.example .env
```

Edit `.env` and set at least one provider:

| Provider | What to set | Cost |
|----------|------------|------|
| **Groq** (recommended) | Get free key at [console.groq.com/keys](https://console.groq.com/keys), set `GROQ_API_KEY=gsk_...` | Free |
| **Ollama** (local, offline) | Install [Ollama](https://ollama.com), run `ollama pull llama3` | Free |

### 3. Run the app

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Usage

1. **Upload documents** via the sidebar (drag & drop or paste a URL)
2. **Click "Process & Index"** to add them to your knowledge base
3. **Select your LLM** provider and model in settings
4. **Choose a mode** (Q&A, Summarize, Extract Tasks, Compare, Explain)
5. **Ask questions** in the chat input

### Example queries

- *"What are the key findings in the Q3 report?"*
- *"Extract all action items from the meeting notes"*
- *"Compare the pricing across these two proposals"*
- *"Explain the technical architecture described in the design doc"*
- *"Summarize this research paper"*

## Project Structure

```
RAG BOT/
├── app.py                  # Streamlit UI (main entry point)
├── core/
│   ├── config.py           # Configuration and environment variables
│   ├── document_loader.py  # Multi-format document loading and chunking
│   ├── vector_store.py     # ChromaDB + BM25 hybrid retrieval engine
│   ├── llm_providers.py    # Groq / Ollama LLM abstraction
│   ├── rag_chain.py        # RAG orchestration with conversation memory
│   └── web_search.py       # DuckDuckGo web search fallback
├── data/
│   ├── uploads/            # Temporary file uploads
│   └── chroma_db/          # Persistent vector database
├── requirements.txt
├── .env.example
└── README.md
```

## Configuration

All settings can be adjusted via `.env` or the Streamlit sidebar:

| Setting | Default | Description |
|---------|---------|-------------|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model for embeddings |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |

## How It Works

1. **Document Processing**: Files are loaded, text is extracted, and split into overlapping chunks that respect sentence boundaries
2. **Embedding**: Each chunk is embedded using a local sentence-transformer model (no API cost)
3. **Indexing**: Embeddings are stored in ChromaDB (vector) and a BM25 index (keyword)
4. **Retrieval**: User queries are expanded into multiple variations, then searched against both indexes. Results are merged using reciprocal rank fusion
5. **Generation**: Retrieved context is injected into a mode-specific system prompt, and the selected LLM generates a cited response
6. **Memory**: Conversation history is maintained for follow-up questions

## Requirements

- Python 3.10+
- ~2GB disk space for the embedding model (downloaded on first run)
- One of: Groq API key (free at console.groq.com/keys) or Ollama installed locally
