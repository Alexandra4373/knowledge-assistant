from src.documents import chunk_pages, load_document


def index_document(path, embedding_generator):
    """Load a file, chunk it, embed the chunks, and return RAG-ready chunks."""
    pages = load_document(path)
    raw_chunks = chunk_pages(pages)
    vectors = embedding_generator.embed_texts([c["text"] for c in raw_chunks])

    indexed = []
    for chunk, vector in zip(raw_chunks, vectors):
        indexed.append(
            {
                "text": chunk["text"],
                "embedding": vector,
                "metadata": {
                    "document_name": chunk["source"],
                    "page": chunk["page"] or "N/A",
                    "chunk_id": chunk["chunk_id"],
                },
            }
        )
    return indexed
