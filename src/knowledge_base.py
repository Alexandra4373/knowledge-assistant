from src.documents import DocumentError, chunk_pages, load_document
from src.timing import timed


def index_document(path, embedding_generator, max_chunks=None):
    """Load a file, chunk it, embed the chunks, and return RAG-ready chunks."""
    with timed("load + chunk"):
        pages = load_document(path)
        raw_chunks = chunk_pages(pages)

    if max_chunks is not None and len(raw_chunks) > max_chunks:
        raise DocumentError(
            f"This document is too large for the demo ({len(raw_chunks)} chunks, "
            f"room for {max_chunks}). Try a shorter file."
        )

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
