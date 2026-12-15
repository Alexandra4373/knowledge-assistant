
from src.similarity import cosine_similarity


def retrieve_relevant_chunks(
    question,
    chunks,
    embedding_generator,
    top_k=3
):
    """
    Retrieve the most relevant document chunks
    based on semantic similarity.
    """

    # Validate the question
    if not question.strip():
        raise ValueError("Question cannot be empty.")

    # Generate an embedding for the user's question
    question_embedding = embedding_generator.embed_text(
        question,
        task_type="RETRIEVAL_QUERY"
    )

    results = []

    # Compare the question against every document chunk
    for chunk in chunks:

        chunk_embedding = chunk["embedding"]

        score = cosine_similarity(
            question_embedding,
            chunk_embedding
        )

        # Preserve the original chunk information
        result = chunk.copy()
        result["similarity_score"] = score

        results.append(result)

    # Sort chunks from highest to lowest similarity
    results.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    # Return the top relevant chunks
    return results[:top_k]
