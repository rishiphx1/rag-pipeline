"""
embedder.py

Purpose:
Convert text chunks into embeddings (vectors of numbers).

Next Step:
The embeddings created here will be stored in FAISS so that
we can perform similarity search.
"""

import ollama


def embed_text(text, model="nomic-embed-text"):
    """
    Convert a single piece of text into an embedding vector.
    """
    response = ollama.embed(
        model=model,
        input=text
    )

    return response.embeddings[0]


def embed_chunks(chunks):
    """
    Add embeddings to every chunk.

    Returns:
    [
        {
            "source": "...",
            "chunk_id": 0,
            "text": "...",
            "embedding": [...]
        }
    ]
    """
    embedded_chunks = []

    for chunk in chunks:
        embedding = embed_text(chunk["text"])

        chunk_with_embedding = chunk.copy()
        chunk_with_embedding["embedding"] = embedding

        embedded_chunks.append(chunk_with_embedding)

    return embedded_chunks


if __name__ == "__main__":
    from src.document_loader import load_documents
    from src.chunker import chunk_documents

    docs = load_documents()
    chunks = chunk_documents(docs)

    embedded = embed_chunks(chunks)

    print(f"Embedded {len(embedded)} chunks.\n")

    first = embedded[0]

    print(f"Source: {first['source']}")
    print(f"Chunk ID: {first['chunk_id']}")
    print(f"Embedding length: {len(first['embedding'])}")
    print(f"First 5 numbers: {first['embedding'][:5]}")