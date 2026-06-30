"""
retriever.py

Purpose:
Take a user's question, convert it into an embedding,
and retrieve the most relevant chunks from FAISS.

Next Step:
The generator will use these chunks as context to answer
the user's question.
"""

from src.embedder import embed_text
from src.vector_store import VectorStore
from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.embedder import embed_chunks


class Retriever:
    def __init__(self, vector_store):
        self.vector_store = vector_store

    def retrieve(self, question, top_k=3):
        """
        Retrieve the most relevant chunks for a question.
        """
        query_embedding = embed_text(question)

        results = self.vector_store.search(
            query_embedding,
            top_k
        )

        return results


if __name__ == "__main__":
    # Build everything from scratch for testing.
    docs = load_documents()
    chunks = chunk_documents(docs)
    embedded = embed_chunks(chunks)

    store = VectorStore()
    store.build(embedded)

    retriever = Retriever(store)

    question = "What is Retrieval Augmented Generation?"

    results = retriever.retrieve(question)

    print(f"\nQuestion:\n{question}\n")

    print("Retrieved Chunks:\n")

    for result in results:
        print(
            f"Source: {result['source']}"
        )
        print(
            f"Chunk ID: {result['chunk_id']}"
        )
        print(
            f"Distance: {result['distance']:.4f}"
        )
        print(
            f"Text Preview:\n"
            f"{result['text'][:150]}"
        )
        print("-" * 50)