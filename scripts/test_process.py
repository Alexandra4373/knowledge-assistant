import sys

from src.documents import chunk_pages, load_document

pages = load_document(sys.argv[1])
chunks = chunk_pages(pages)

print(f"Pages with text: {len(pages)}")
print(f"Chunks: {len(chunks)}")
print(f"Average chunk length: {sum(len(c['text']) for c in chunks) // len(chunks)}")
print("\nFirst chunk:")
print(chunks[0])
