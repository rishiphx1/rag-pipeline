"""
chunker.py

Purpose:
Break large documents into smaller chunks that can be embedded and searched.

Next Step:
The chunks created here will be converted into embeddings in embedder.py.
"""


def chunk_text(text, chunk_size=500, overlap=100):
    """
    Split text into overlapping chunks.

    Args:
        text: The document text.
        chunk_size: Maximum characters per chunk.
        overlap: Characters shared between chunks.

    Returns:
        List of text chunks.
    """
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk)

        # Move forward while keeping some overlap.
        start += chunk_size - overlap

    return chunks


def chunk_documents(documents, chunk_size=500, overlap=100):
    """
    Convert loaded documents into chunk dictionaries.

    Returns:
        [
            {
                "source": "sample.txt",
                "chunk_id": 0,
                "text": "some text"
            }
        ]
    """
    all_chunks = []

    for document in documents:
        chunks = chunk_text(
            document["text"],
            chunk_size,
            overlap
        )

        for index, chunk in enumerate(chunks):
            all_chunks.append(
                {
                    "source": document["source"],
                    "chunk_id": index,
                    "text": chunk
                }
            )

    return all_chunks


if __name__ == "__main__":
    from document_loader import load_documents

    docs = load_documents()
    chunks = chunk_documents(docs)

    print(f"Created {len(chunks)} chunks.\n")

    for chunk in chunks:
        print(
            f"{chunk['source']} | "
            f"Chunk {chunk['chunk_id']} | "
            f"{len(chunk['text'])} chars"
        )
        for chunk in chunks:
            print("\n" + "=" * 50)
            print(f"Chunk {chunk['chunk_id']}")
            print(chunk["text"][:100])  # print first 100 chars