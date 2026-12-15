
from src.retrieval import retrieve_relevant_chunks
from src.embeddings import EmbeddingGenerator


def main():
    generator = EmbeddingGenerator()

    # Sample document chunks
    texts = [
        "Python dictionaries store information as key-value pairs.",
        "Machine learning models learn patterns from data.",
        "Data engineers build and maintain data pipelines."
    ]

    # Generate document embeddings once
    chunks = []

    for text in texts:
        embedding = generator.embed_text(
            text,
            task_type="RETRIEVAL_DOCUMENT"
        )

        chunks.append({
            "text": text,
            "embedding": embedding,
            "metadata": {
                "document_name": "sample_tutorial.txt",
                "page": 1
            }
        })

    # Test retrieval
    results = retrieve_relevant_chunks(
        question="How do Python dictionaries organize information?",
        chunks=chunks,
        embedding_generator=generator,
        top_k=2
    )

    # Display results
    for result in results:
        print("\nSimilarity:", round(result["similarity_score"], 4))
        print("Text:", result["text"])
        print("Source:", result["metadata"]["document_name"])


if __name__ == "__main__":
    main()
