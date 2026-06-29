---
description: RAG pipeline architecture, conventions, and coding standards
alwaysApply: true
---

# RAG Pipeline Rules

## Project layout

- `data/` — raw source documents only; never write processed output here
- `chunks/` — chunked text artifacts (JSON or similar)
- `indexes/` — FAISS and other retrieval indexes
- `src/` — all application logic (ingest, chunk, embed, index, query)
- `tests/` — unit and integration tests mirroring `src/` modules

Keep stages separable: each pipeline step should be callable on its own.

## Dependencies

Use packages already in `requirements.txt`: `faiss-cpu`, `numpy`, `PyPDF2`, `ollama`, `python-dotenv`, `requests`. Add new deps to `requirements.txt` with pinned or minimum versions. When introducing a dependency, briefly explain its role (e.g. why FAISS for vector search, why Ollama for local embeddings).

## Configuration

- Load secrets and model names from `.env` via `python-dotenv`; never hardcode API keys
- Use sensible defaults in code; override via environment variables
- Document new env vars in `.env` as commented placeholders

## Teaching & simplicity

- Explain every concept before writing code
- Prefer simple code over clever code
- Add beginner-friendly comments that explain *why*, not just *what*
- Keep files under 80 lines; split into new modules when a file grows
- Explain why every library is used when adding or importing one
- Avoid abstractions unless necessary — duplicate a few lines rather than introduce indirection

## Code style

- Python 3 with type hints on public functions
- Prefer plain functions and small modules over classes or frameworks
- Use `pathlib.Path` for file paths; resolve paths relative to project root
- Log progress for long-running steps (ingestion, embedding, indexing)

## RAG conventions

- **Ingestion**: support PDF via PyPDF2; preserve source metadata (filename, page) on each chunk
- **Chunking**: store chunks under `chunks/` with stable IDs linking back to source
- **Embeddings**: use Ollama for local embedding generation when possible
- **Indexing**: persist FAISS indexes under `indexes/`; save metadata (chunk ID map) alongside the index file
- **Retrieval**: return top-k chunks with scores and source metadata before LLM generation

## Testing

- Add tests in `tests/` for chunking, index build/load, and retrieval
- Use small fixture files; do not commit large documents
- Mock Ollama/API calls in unit tests

## Do not

- Commit `.env`, raw data, indexes, or chunks (see `.gitignore`)
- Mix retrieval logic with prompt/LLM formatting in the same function
- Silently swallow errors during ingestion or indexing
