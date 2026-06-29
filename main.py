"""
main.py

Purpose:
Run the complete Retrieval-Augmented Generation (RAG) pipeline.

Flow:
Documents -> Chunks -> Embeddings -> FAISS ->
Retriever -> LLM -> Final Answer

This file does not contain any RAG logic itself.
It simply orchestrates all the components.
"""

from src.document_loader import load_documents
from src.chunker import chunk_documents
from src.embedder import embed_chunks
from src.vector_store import VectorStore
from src.retriever import Retriever
from src.generator import Generator


def build_pipeline():
    """
    Build the knowledge base from the documents.

    Returns:
        A Retriever object and a Generator object.
    """
    print("Loading documents...")
    documents = load_documents()

    print(f"Loaded {len(documents)} document(s).")

    print("Creating chunks...")
    chunks = chunk_documents(documents)

    print(f"Created {len(chunks)} chunk(s).")

    print("Generating embeddings...")
    embedded_chunks = embed_chunks(chunks)

    print("Building FAISS index...")
    store = VectorStore()
    store.build(embedded_chunks)

    retriever = Retriever(store)
    generator = Generator()

    print("RAG pipeline is ready.\n")

    return retriever, generator


def ask_question(retriever, generator):
    """
    Continuously ask questions until the user exits.
    """
    while True:
        question = input(
            "\nAsk a question (or type 'exit'): "
        ).strip()

        if question.lower() == "exit":
            print("Goodbye!")
            break

        results = retriever.retrieve(
            question,
            top_k=3
        )

        if not results:
            print(
                "\nNo relevant information found "
                "in the documents."
            )
            continue

        answer = generator.generate(
            question,
            results
        )

        print("\nAnswer:")
        print(answer)

        print("\nSources:")
        for chunk in results:
            print(
                f"- {chunk['source']} "
                f"(chunk {chunk['chunk_id']})"
            )


if __name__ == "__main__":
    retriever, generator = build_pipeline()
    ask_question(retriever, generator)