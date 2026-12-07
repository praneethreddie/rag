# RAG Document Q&A Assistant

A FastAPI application for asking questions about uploaded PDF documents. It indexes PDF pages with LangChain and ChromaDB, then answers questions with OpenAI models and returns source citations.

## Requirements

- Python 3.10 or later
- An OpenAI API key

## Setup

1. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

3. Create a `.env` file in the project root and set your API key:

   ```env
   OPENAI_API_KEY=your-openai-api-key
   ```

   The `.env` file is ignored by Git. Do not commit API keys or other secrets.

4. Start the development server:

   ```powershell
   uvicorn app.main:app --reload
   ```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) for the web interface. Interactive API documentation is available at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## API

- `GET /health` — check that the service is running.
- `POST /ingest` — upload a PDF for indexing. Optional form fields: `chunk_size` and `chunk_overlap`.
- `POST /ask` — submit a JSON body such as `{"question":"What does the document say?","top_k":4}`.

Answers are grounded in indexed document passages and include citations with source names and page numbers. The `top_k` value must be between 1 and 15.

## Configuration

Set these optional environment variables in `.env` to override the defaults:

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | Required | API key used for embeddings and chat completions |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Directory for the local ChromaDB index |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `CHUNK_SIZE` | `900` | Text chunk size used during PDF ingestion |
| `CHUNK_OVERLAP` | `120` | Overlap between text chunks |
| `TOP_K` | `4` | Number of passages retrieved by default |

Uploaded PDFs and the generated ChromaDB index are stored locally under `data/` and `chroma_db/`; neither is tracked by Git.
# rag
