"""
vector_store.py

Purpose:
Store embeddings in FAISS and perform similarity search.

Next Step:
The retriever will use this index to find the most relevant chunks.
"""

import faiss
import numpy as np

DISTANCE_THRESHOLD = 1.1


class VectorStore:
    def __init__(self):
        self.index = None
        self.chunks = []

    def build(self, embedded_chunks):
        """
        Build a FAISS index from embedded chunks.
        """
        self.chunks = embedded_chunks

        embeddings = np.array(
            [chunk["embedding"] for chunk in embedded_chunks],
            dtype="float32"
        )

        # Number of dimensions in each embedding.
        dimension = embeddings.shape[1]

        # IndexFlatL2 performs Euclidean distance search.
        self.index = faiss.IndexFlatL2(dimension)

        # Add all vectors to the index.
        self.index.add(embeddings)

    def search(self, query_embedding, top_k=3):
        """
        Find the most similar chunks.
        """
        query = np.array(
            [query_embedding],
            dtype="float32"
        )

        distances, indices = self.index.search(
            query,
            top_k
        )

        results = []

        for distance, index in zip(
            distances[0],
            indices[0]
        ):
            # Ignore chunks that are too far away.
            if distance > DISTANCE_THRESHOLD:
                continue

            chunk = self.chunks[index]

            results.append(
                {
                    "source": chunk["source"],

                    "chunk_id": chunk["chunk_id"],
                    "text": chunk["text"],
                    "distance": float(distance)
                }
            )

        return results


if __name__ == "__main__":
    from src.document_loader import load_documents
    from src.chunker import chunk_documents
    from src.embedder import embed_chunks, embed_text

    docs = load_documents()
    chunks = chunk_documents(docs)
    embedded = embed_chunks(chunks)

    store = VectorStore()
    store.build(embedded)

    print(f"Indexed {len(embedded)} chunks.")

    query = "What is Retrieval Augmented Generation?"

    query_embedding = embed_text(query)

    results = store.search(query_embedding)

    print("\nTop Results:\n")

    for result in results:
        print(
            f"Chunk {result['chunk_id']} "
            f"(distance={result['distance']:.4f})"
        )