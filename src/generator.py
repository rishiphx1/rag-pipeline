"""
generator.py

Purpose:
Use retrieved chunks as context and ask the LLM to answer
the user's question.

Next Step:
main.py will connect the entire RAG pipeline together.
"""

import ollama


class Generator:
    def __init__(self, model="llama3.2"):
        self.model = model

    def generate(self, question, retrieved_chunks):
        """
        Generate an answer using retrieved context.
        """

        context = "\n\n".join(
            chunk["text"]
            for chunk in retrieved_chunks
        )

        prompt = f"""
You are a helpful assistant.

Answer the question using ONLY the context below.

If the answer is not in the context, say:
"I could not find the answer in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

        response = ollama.generate(
            model=self.model,
            prompt=prompt
        )

        return response["response"]


if __name__ == "__main__":
    from src.document_loader import load_documents
    from src.chunker import chunk_documents
    from src.embedder import embed_chunks
    from src.vector_store import VectorStore
    from src.retriever import Retriever

    docs = load_documents()
    chunks = chunk_documents(docs)
    embedded = embed_chunks(chunks)

    store = VectorStore()
    store.build(embedded)

    retriever = Retriever(store)

    question = "What is Retrieval Augmented Generation?"

    results = retriever.retrieve(
        question,
        top_k=1
    )

    generator = Generator()

    answer = generator.generate(
        question,
        results
    )

    print("\nQuestion:")
    print(question)

    print("\nAnswer:")
    print(answer)