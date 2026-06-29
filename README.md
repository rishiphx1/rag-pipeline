# RAG Pipeline

A retrieval-augmented generation pipeline for ingesting documents, chunking text, building indexes, and querying with an LLM.

## Project structure

```
rag-pipeline/
├── data/          # Raw source documents
├── indexes/       # Vector / search indexes
├── chunks/        # Processed text chunks
├── src/           # Application code
├── tests/         # Tests
├── requirements.txt
├── .env           # Environment variables (not committed)
└── .gitignore
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# Edit .env with your API keys and model settings
```

## Usage

_TBD — add ingestion, indexing, and query commands as you build each stage._
