from src.retrieval import retrieve_relevant_chunks


def test_most_relevant_chunk_ranks_first(chunks, embedder):
    results = retrieve_relevant_chunks(
        "Tell me about python", chunks, embedder, top_k=2
    )
    assert len(results) == 2
    assert results[0]["metadata"]["document_name"] == "python.pdf"
    assert results[0]["similarity_score"] >= results[1]["similarity_score"]
